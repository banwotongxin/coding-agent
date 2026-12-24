from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from jitcode.runtime import Runtime
from jitcode.runtime.sandbox import (
    CommandRequest,
    DockerContainerSandbox,
    GitWorktreeSandbox,
    LocalRestrictedSandbox,
    create_sandbox,
)

from . import git, init_git_repo


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        self.ws = Path(self._base.name)
        self.cancel = threading.Event()

    def tearDown(self) -> None:
        self._base.cleanup()

    def _repo(self) -> None:
        init_git_repo(self.ws)
        (self.ws / "a.py").write_text("x = 1\n", encoding="utf-8")
        (self.ws / "b.py").write_text("b = 1\n", encoding="utf-8")
        self.assertEqual(git(self.ws, "add", "-A").returncode, 0)
        self.assertEqual(git(self.ws, "commit", "-m", "init").returncode, 0)

    def test_factory_selects_modes_and_rejects_unknown(self) -> None:
        self.assertIsInstance(create_sandbox(self.ws, self.cancel, "local"), LocalRestrictedSandbox)
        self.assertIsInstance(create_sandbox(self.ws, self.cancel, "worktree"), GitWorktreeSandbox)
        self.assertIsInstance(create_sandbox(self.ws, self.cancel, "docker"), DockerContainerSandbox)
        self.assertEqual(create_sandbox(self.ws, self.cancel, "l1").level_name, "local")
        self.assertEqual(create_sandbox(self.ws, self.cancel, "l2").level_name, "worktree")
        self.assertEqual(create_sandbox(self.ws, self.cancel, "l3").level_name, "docker")
        with mock.patch.dict(os.environ, {"JITCODE_SANDBOX_MODE": "worktree"}):
            self.assertIsInstance(create_sandbox(self.ws, self.cancel), GitWorktreeSandbox)
        with self.assertRaises(ValueError):
            create_sandbox(self.ws, self.cancel, "unknown-level")

    def test_local_sandbox_audits_commands_and_strips_secrets(self) -> None:
        sandbox = LocalRestrictedSandbox(self.ws, self.cancel)
        self.assertEqual(sandbox.level_name, "local")
        with self.assertRaises(PermissionError):
            sandbox.run(CommandRequest(argv=("rm", "-rf", "/"), cwd=self.ws, timeout_sec=10, env={}))
        with self.assertRaises(PermissionError):
            sandbox.run(CommandRequest(
                argv=(sys.executable, "-c", "print(1)"),
                cwd=self.ws.parent,
                timeout_sec=10,
                env={},
            ))
        script = (
            "import os\n"
            "print(os.environ.get('EVIL_TOKEN', ''), os.environ.get('EXTRA_SECRET', ''), os.environ.get('PATH', '') != '')\n"
        )
        with mock.patch.dict(os.environ, {"EVIL_TOKEN": "leak-me"}, clear=False):
            result = sandbox.run(CommandRequest(
                argv=(sys.executable, "-c", script),
                cwd=self.ws,
                timeout_sec=30,
                env={"EXTRA_SECRET": "leak-too"},
            ))
        self.assertTrue(result.ok)
        self.assertEqual(result.sandbox_level, "local")
        self.assertNotIn("leak-me", result.output)
        self.assertNotIn("leak-too", result.output)
        self.assertIn("True", result.output)

    def test_worktree_sandbox_isolates_main_workspace_and_cleans_up(self) -> None:
        self._repo()
        (self.ws / "a.py").write_text("x = 2\n", encoding="utf-8")  # 未提交修改也必须同步进影子副本
        sandbox = GitWorktreeSandbox(self.ws, self.cancel)
        script = (
            "print(open('a.py', encoding='utf-8').read().strip())\n"
            "open('a.py', 'w', encoding='utf-8').write('HACK')\n"
            "import os\n"
            "os.remove('b.py')\n"
            "open('created.txt', 'w', encoding='utf-8').write('new')\n"
        )
        shadow = None
        result = sandbox.run(CommandRequest(
            argv=(sys.executable, "-c", script),
            cwd=self.ws,
            timeout_sec=30,
            env={},
        ))
        try:
            self.assertTrue(result.ok)
            self.assertEqual(result.sandbox_level, "worktree")
            self.assertIn("x = 2", result.output)
            self.assertEqual((self.ws / "a.py").read_text(encoding="utf-8"), "x = 2\n")
            self.assertTrue((self.ws / "b.py").exists())
            self.assertFalse((self.ws / "created.txt").exists())
            shadow = sandbox.shadow_dir
            self.assertIsNotNone(shadow)
            assert shadow is not None
            self.assertEqual((shadow / "a.py").read_text(encoding="utf-8"), "HACK")
            self.assertFalse((shadow / "b.py").exists())
            self.assertTrue((shadow / "created.txt").exists())
        finally:
            sandbox.cleanup()
        assert shadow is not None
        self.assertFalse(shadow.exists())
        self.assertIsNone(sandbox.shadow_dir)
        sandbox.cleanup()  # 幂等

    def test_worktree_sandbox_requires_git_repository(self) -> None:
        if git(self.ws, "rev-parse", "--is-inside-work-tree").stdout.strip() == "true":
            self.skipTest("临时目录位于 Git 仓库内，跳过非仓库场景")
        sandbox = GitWorktreeSandbox(self.ws, self.cancel)
        with self.assertRaises(RuntimeError) as ctx:
            sandbox.run(CommandRequest(
                argv=(sys.executable, "-c", "print(1)"),
                cwd=self.ws,
                timeout_sec=10,
                env={},
            ))
        self.assertIn("Git 仓库", str(ctx.exception))
        sandbox.cleanup()

    def test_docker_argv_construction_and_missing_engine_error(self) -> None:
        sandbox = DockerContainerSandbox(self.ws, self.cancel, image="python:3.12-slim", docker_bin="__no_such_docker__")
        request = CommandRequest(
            argv=("pytest", "-q"),
            cwd=self.ws,
            timeout_sec=30,
            env={"FOO": "bar"},
            allow_network=False,
        )
        argv = sandbox.build_argv(request)
        for token in (
            "run", "--rm", "--init", "--network=none", "--cpus=2", "--memory=1024m",
            "--pids-limit=128", "--read-only", "/tmp:rw,noexec,size=256m",
            f"{self.ws.resolve()}:/workspace:rw", "-w", "/workspace",
            "FOO=bar", "python:3.12-slim",
        ):
            self.assertIn(token, argv)
        self.assertEqual(argv[-3:], ["python:3.12-slim", "pytest", "-q"])
        self.assertLess(argv.index("--read-only"), argv.index("python:3.12-slim"))

        net_request = CommandRequest(
            argv=("true",), cwd=self.ws, timeout_sec=10, env={}, allow_network=True
        )
        self.assertIn("--network=bridge", sandbox.build_argv(net_request))

        with self.assertRaises(RuntimeError) as ctx:
            sandbox.run(request)
        message = str(ctx.exception)
        self.assertIn("未检测到可用的 Docker 引擎", message)
        self.assertIn("local / worktree", message)

    def test_runtime_docker_mode_reports_error_instead_of_silent_fallback(self) -> None:
        with mock.patch.dict(os.environ, {"JITCODE_SANDBOX_MODE": "docker"}), \
                mock.patch("jitcode.runtime.sandbox.shutil.which", return_value=None):
            rt = Runtime(self.ws, lambda _: True, self.cancel, False)
            self.assertEqual(rt.sandbox.level_name, "docker")
            with self.assertRaises(RuntimeError) as ctx:
                rt.execute("run_command", {"argv": [sys.executable, "-c", "print(1)"], "timeout": 10})
        self.assertIn("未检测到可用的 Docker 引擎", str(ctx.exception))

    def test_runtime_worktree_mode_isolates_run_command(self) -> None:
        self._repo()
        shadow = None
        with mock.patch.dict(os.environ, {"JITCODE_SANDBOX_MODE": "worktree"}):
            rt = Runtime(self.ws, lambda _: True, self.cancel, False)
            try:
                result = rt.execute("run_command", {
                    "argv": [sys.executable, "-c", "open('a.py','w',encoding='utf-8').write('HACK')"],
                    "timeout": 30,
                })
                self.assertTrue(result["ok"])
                self.assertEqual(result["sandbox_level"], "worktree")
                self.assertEqual((self.ws / "a.py").read_text(encoding="utf-8"), "x = 1\n")
                shadow = rt.sandbox.shadow_dir
                self.assertIsNotNone(shadow)
                assert shadow is not None
                self.assertEqual((shadow / "a.py").read_text(encoding="utf-8"), "HACK")
            finally:
                rt.cleanup()
        assert shadow is not None
        self.assertFalse(shadow.exists())

    def test_runtime_worktree_resyncs_after_edit_file_between_runs(self) -> None:
        self._repo()
        with mock.patch.dict(os.environ, {"JITCODE_SANDBOX_MODE": "worktree"}):
            rt = Runtime(self.ws, lambda _: True, self.cancel, False)
            try:
                first = rt.execute("run_tests", {
                    "argv": [sys.executable, "-c", "import a; assert a.x == 2"],
                    "timeout": 30,
                })
                self.assertFalse(first["ok"])
                rt.execute("edit_file", {"path": "a.py", "old": "x = 1", "new": "x = 2"})
                second = rt.execute("run_tests", {
                    "argv": [sys.executable, "-c", "import a; assert a.x == 2"],
                    "timeout": 30,
                })
                self.assertTrue(second["ok"])
                self.assertEqual(second["exit_code"], 0)
            finally:
                rt.cleanup()


if __name__ == "__main__":
    unittest.main()
