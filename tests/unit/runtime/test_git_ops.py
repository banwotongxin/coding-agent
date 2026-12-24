from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from jitcode.runtime import Runtime

from . import git, init_git_repo


class GitOpsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        self.ws = Path(self._base.name)
        init_git_repo(self.ws)
        (self.ws / "a.py").write_text("x = 1\n", encoding="utf-8")
        (self.ws / ".env").write_text("SECRET_TOKEN=old\n", encoding="utf-8")
        self.assertEqual(git(self.ws, "add", "-A", "-f").returncode, 0)
        self.assertEqual(git(self.ws, "commit", "-m", "init").returncode, 0)
        (self.ws / "a.py").write_text("x = 2\n", encoding="utf-8")
        (self.ws / ".env").write_text("SECRET_TOKEN=new\n", encoding="utf-8")
        (self.ws / "cert.pem").write_text("PRIVATE KEY\n", encoding="utf-8")
        (self.ws / "notes.py").write_text("# untouched\n", encoding="utf-8")
        self.cancel = threading.Event()

    def tearDown(self) -> None:
        self._base.cleanup()

    def _rt(self, readonly: bool = False, approve=None) -> Runtime:
        return Runtime(self.ws, approve or (lambda _: True), self.cancel, readonly)

    def test_status_diff_log_show_filter_private_paths(self) -> None:
        rt = self._rt()
        status = rt.execute("git_status", {})
        self.assertTrue(status["ok"])
        self.assertIn("## ", status["output"])
        self.assertIn("a.py", status["output"])
        for secret_path in (".env", "cert.pem"):
            self.assertNotIn(secret_path, status["output"])
        self.assertNotIn("SECRET", status["output"])

        diff = rt.execute("git_diff", {})
        self.assertTrue(diff["ok"])
        self.assertIn("+x = 2", diff["output"])
        self.assertNotIn("SECRET", diff["output"])
        self.assertNotIn(".env", diff["output"])
        self.assertNotIn("PRIVATE KEY", diff["output"])

        specific = rt.execute("git_diff", {"path": "a.py"})
        self.assertIn("+x = 2", specific["output"])

        self.assertEqual(git(self.ws, "add", "a.py").returncode, 0)
        staged = rt.execute("git_diff", {"staged": True})
        self.assertIn("+x = 2", staged["output"])
        unstaged = rt.execute("git_diff", {})
        self.assertNotIn("+x = 2", unstaged["output"])

        log = rt.execute("git_log", {"n": 1})
        self.assertTrue(log["ok"])
        self.assertIn("init", log["output"])
        self.assertEqual(len([ln for ln in log["output"].splitlines() if ln.strip()]), 1)

        show = rt.execute("git_show", {"commit": "HEAD"})
        self.assertTrue(show["ok"])
        self.assertIn("a.py", show["output"])
        self.assertNotIn("SECRET", show["output"])
        self.assertNotIn("PRIVATE KEY", show["output"])

    def test_parameter_injection_and_validation_blocked(self) -> None:
        rt = self._rt()
        for args in (
            {"path": "--output=hack.txt"},
            {"path": "-p"},
        ):
            with self.assertRaises(ValueError):
                rt.execute("git_diff", args)
        with self.assertRaises(ValueError):
            rt.execute("git_show", {"commit": "--output=hack.txt"})
        with self.assertRaises(ValueError):
            rt.execute("git_show", {"commit": "HEAD; echo hacked"})
        with self.assertRaises(ValueError):
            rt.execute("git_log", {"n": 0})
        with self.assertRaises(ValueError):
            rt.execute("git_log", {"n": 31})
        self.assertFalse((self.ws / "hack.txt").exists())

        weird = rt.execute("git_diff", {"path": "a.py; echo hacked"})
        self.assertNotIn("hacked\nhacked", weird["output"])

    def test_readonly_git_tools_need_no_approval(self) -> None:
        approvals: list[str] = []
        rt = self._rt(readonly=True, approve=lambda d: approvals.append(d) or True)
        for name, args in (
            ("git_status", {}),
            ("git_diff", {}),
            ("git_log", {}),
            ("git_show", {"commit": "HEAD"}),
        ):
            result = rt.execute(name, args)
            self.assertIn("ok", result)
        self.assertEqual(approvals, [])


if __name__ == "__main__":
    unittest.main()
