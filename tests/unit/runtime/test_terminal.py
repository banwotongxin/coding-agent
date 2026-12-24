from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from jitcode.runtime import Runtime
from jitcode.runtime.guard import sanitized_env
from jitcode.runtime.terminal import decode_prefix, run_process


def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class TerminalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        self.ws = Path(self._base.name)
        self.cancel = threading.Event()

    def tearDown(self) -> None:
        self._base.cleanup()

    def test_utf8_truncation_boundary_and_post_64k_highlights(self) -> None:
        raw = ("中" * 22000 + "\n").encode("utf-8")
        self.assertEqual(65536 % 3, 1)
        self.assertNotIn("\ufffd", decode_prefix(raw))

        script = (
            "import sys\n"
            "sys.stdout.write('中' * 22000 + '\\n')\n"
            "sys.stdout.write('AssertionError: expected 12, got 10\\n')\n"
        )
        env = sanitized_env({"PYTHONIOENCODING": "utf-8"})
        result = run_process(
            [sys.executable, "-X", "utf8", "-c", script],
            cwd=self.ws,
            env=env,
            timeout_sec=30,
            cancel=threading.Event(),
        )
        self.assertTrue(result.truncated)
        self.assertNotIn("\ufffd", result.output)
        self.assertIn("中", result.output)
        self.assertIn("[输出已截断]", result.output)
        self.assertIn("AssertionError: expected 12, got 10", result.stream_highlights)

    def test_shell_false_has_no_command_injection(self) -> None:
        approvals: list[str] = []
        rt = Runtime(self.ws, lambda d: approvals.append(d) or True, self.cancel, False)
        result = rt.execute("run_command", {
            "argv": [sys.executable, "-c", "print('safe')", "; echo HACKED", "&&", "whoami"],
            "timeout": 30,
        })
        self.assertTrue(result["ok"])
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("safe", result["output"])
        self.assertNotIn("HACKED", result["output"])
        self.assertEqual(result["sandbox_level"], "local")
        self.assertEqual(len(approvals), 1)

    def test_timeout_kills_whole_process_tree_and_releases_files(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="jitcode_term_test_"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        script = tmp / "spawn.py"
        script.write_text(
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "open('child.pid', 'w').write(str(child.pid))\n"
            "time.sleep(30)\n",
            encoding="utf-8",
        )
        start = time.monotonic()
        result = run_process(
            [sys.executable, str(script)],
            cwd=tmp,
            env=sanitized_env(),
            timeout_sec=1,
            cancel=threading.Event(),
        )
        elapsed = time.monotonic() - start
        self.assertLess(elapsed, 4.0)
        self.assertFalse(result.ok)
        self.assertTrue(result.truncated)
        self.assertIn("执行超时", result.output)

        pid_file = tmp / "child.pid"
        self.assertTrue(pid_file.exists(), "child process should have started")
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        while _pid_alive(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(_pid_alive(child_pid), "grandchild process should be killed with tree")
        # Windows 下若子进程未彻底退出，删除其工作目录会报 WinError 32
        shutil.rmtree(tmp)

    def test_cancel_raises_interrupted_error_quickly(self) -> None:
        cancel = threading.Event()
        rt = Runtime(self.ws, lambda _: True, cancel, False)
        captured: dict[str, BaseException] = {}

        def worker() -> None:
            try:
                rt.execute("run_command", {
                    "argv": [sys.executable, "-c", "import time; time.sleep(30)"],
                    "timeout": 20,
                })
            except BaseException as exc:  # noqa: BLE001
                captured["exc"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        time.sleep(0.4)
        started = time.monotonic()
        cancel.set()
        thread.join(5)
        elapsed = time.monotonic() - started
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(captured.get("exc"), InterruptedError)
        self.assertLess(elapsed, 2.5)


if __name__ == "__main__":
    unittest.main()
