from __future__ import annotations

import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path

from jitcode.runtime import ChangeJournal, Runtime


class FileOpsAndUndoTests(unittest.TestCase):
    def setUp(self) -> None:
        self._base = tempfile.TemporaryDirectory()
        self.ws = Path(self._base.name)
        self.cancel = threading.Event()
        self.approvals: list[str] = []

    def tearDown(self) -> None:
        self._base.cleanup()

    def _rt(self, approve=None, readonly=False) -> Runtime:
        if approve is None:
            def approve(desc: str) -> bool:
                self.approvals.append(desc)
                return True
        return Runtime(self.ws, approve, self.cancel, readonly)

    def test_atomic_write_overwrite_and_mode_preservation(self) -> None:
        rt = self._rt()
        result = rt.execute("write_file", {"path": "pkg/a.py", "content": "v1\n"})
        self.assertTrue(result["ok"])
        target = self.ws / "pkg" / "a.py"
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["a.py"])

        with self.assertRaises(ValueError):
            rt.execute("write_file", {"path": "pkg/a.py", "content": "v2\n"})
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")

        rt.execute("write_file", {"path": "pkg/a.py", "content": "v2\n", "overwrite": True})
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")
        self.assertIn("-v1", self.approvals[-1])
        self.assertIn("+v2", self.approvals[-1])
        self.assertIn("+v2", rt.diff())

        if os.name != "nt":
            target.chmod(0o640)
        rt.execute("edit_file", {"path": "pkg/a.py", "old": "v2", "new": "v3"})
        self.assertEqual(target.read_text(encoding="utf-8"), "v3\n")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(target.stat().st_mode) & 0o777, 0o640)
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["a.py"])

        with self.assertRaises(ValueError):
            rt.execute("write_file", {"path": "pkg/bad.py", "content": "a\x00b"})
        with self.assertRaises(ValueError):
            rt.execute("write_file", {"path": "pkg/a.py", "content": "v3\n", "overwrite": True})

    def test_edit_file_line_range_disambiguates(self) -> None:
        target = self.ws / "cart.py"
        target.write_text("alpha\npass\nbeta\npass\n", encoding="utf-8")
        rt = self._rt()
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "pass", "new": "done"})
        rt.execute("edit_file", {"path": "cart.py", "old": "pass", "new": "done", "start_line": 2, "end_line": 2})
        self.assertEqual(target.read_text(encoding="utf-8"), "alpha\ndone\nbeta\npass\n")
        rt.execute("edit_file", {"path": "cart.py", "old": "pass", "new": "done", "start_line": 4})
        self.assertEqual(target.read_text(encoding="utf-8"), "alpha\ndone\nbeta\ndone\n")
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "pass", "new": "x"})
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "beta", "new": "x", "start_line": 0})
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "beta", "new": "x", "start_line": 3, "end_line": 2})
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "beta", "new": "x", "start_line": 3, "end_line": 99})
        with self.assertRaises(ValueError):
            rt.execute("edit_file", {"path": "cart.py", "old": "done", "new": "x", "start_line": 1, "end_line": 4})
        self.assertEqual(target.read_text(encoding="utf-8"), "alpha\ndone\nbeta\ndone\n")

    def test_step_undo_and_full_undo_stack(self) -> None:
        target = self.ws / "a.py"
        target.write_text("v1\n", encoding="utf-8")
        rt = self._rt()
        rt.execute("edit_file", {"path": "a.py", "old": "v1", "new": "v2"})
        rt.execute("edit_file", {"path": "a.py", "old": "v2", "new": "v3"})
        self.assertEqual(target.read_text(encoding="utf-8"), "v3\n")
        self.assertEqual(len(rt.journal.steps), 2)

        message = rt.undo_last(1)
        self.assertIn("1", message)
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")
        self.assertEqual(len(rt.journal.steps), 1)
        self.assertIn("-v1", rt.diff())
        self.assertIn("+v2", rt.diff())

        # 同一文件连续多步回退（跨越多步时仅校验当前磁盘最新版本）
        rt.execute("edit_file", {"path": "a.py", "old": "v2", "new": "v3"})
        rt.execute("edit_file", {"path": "a.py", "old": "v3", "new": "v4"})
        rt.undo_last(2)
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")
        self.assertEqual(len(rt.journal.steps), 1)

        message = rt.undo()
        self.assertIn("1", message)
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")
        self.assertEqual(rt.changes, {})
        self.assertEqual(rt.diff(), "")
        self.assertEqual(rt.undo(), "没有可撤销的改动")

    def test_undo_and_edit_stop_on_external_user_modification(self) -> None:
        target = self.ws / "a.py"
        target.write_text("v1\n", encoding="utf-8")
        rt = self._rt()
        rt.execute("edit_file", {"path": "a.py", "old": "v1", "new": "v2"})
        target.write_text("v2\n# user hand edit\n", encoding="utf-8")

        with self.assertRaises(RuntimeError) as ctx:
            rt.undo_last(1)
        self.assertIn("冲突", str(ctx.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n# user hand edit\n")

        with self.assertRaises(RuntimeError) as ctx2:
            rt.execute("edit_file", {"path": "a.py", "old": "# user hand edit", "new": "# agent edit"})
        self.assertIn("外部修改", str(ctx2.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n# user hand edit\n")

    def test_undo_all_is_atomic_when_any_file_conflicts(self) -> None:
        a, b = self.ws / "a.py", self.ws / "b.py"
        a.write_text("a1\n", encoding="utf-8")
        b.write_text("b1\n", encoding="utf-8")
        rt = self._rt()
        rt.execute("edit_file", {"path": "a.py", "old": "a1", "new": "a2"})
        rt.execute("edit_file", {"path": "b.py", "old": "b1", "new": "b2"})
        b.write_text("b2\n# user\n", encoding="utf-8")
        with self.assertRaises(RuntimeError) as ctx:
            rt.undo()
        self.assertIn("冲突", str(ctx.exception))
        self.assertEqual(a.read_text(encoding="utf-8"), "a2\n")
        self.assertEqual(b.read_text(encoding="utf-8"), "b2\n# user\n")

    def test_legacy_changes_roundtrip_and_old_archive_undo(self) -> None:
        target = self.ws / "a.py"
        target.write_bytes(b"v1\n")
        rt = self._rt()
        rt.execute("edit_file", {"path": "a.py", "old": "v1", "new": "v2"})
        legacy = rt.changes
        self.assertEqual(legacy, {"a.py": ["v1\n", "v2\n"]})

        rt2 = self._rt()
        rt2.changes = legacy
        self.assertIn("-v1", rt2.diff())
        self.assertIn("+v2", rt2.diff())
        rt2.undo()
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")

        # 旧存档：新建文件与删除文件
        created = self.ws / "new.py"
        created.write_bytes(b"hello\n")
        rt3 = self._rt()
        rt3.changes = {"new.py": [None, "hello\n"]}
        self.assertIn("+hello", rt3.diff())
        rt3.undo()
        self.assertFalse(created.exists())

        rt4 = self._rt()
        rt4.changes = {"deleted.py": ["old\n", None]}
        self.assertIn("-old", rt4.diff())
        rt4.undo()
        self.assertEqual((self.ws / "deleted.py").read_text(encoding="utf-8"), "old\n")

        with self.assertRaises(ValueError):
            rt4.changes = {"bad.py": ["only-one"]}
        journal = ChangeJournal.from_legacy_dict({})
        self.assertEqual(journal.to_legacy_dict(), {})

    def test_delete_and_rename_with_undo(self) -> None:
        rt = self._rt()
        rt.execute("write_file", {"path": "a.py", "content": "data\n"})
        rt.execute("delete_file", {"path": "a.py"})
        self.assertFalse((self.ws / "a.py").exists())
        rt.undo_last(1)
        self.assertEqual((self.ws / "a.py").read_text(encoding="utf-8"), "data\n")

        rt.execute("rename_file", {"path": "a.py", "new_path": "sub/b.py"})
        self.assertFalse((self.ws / "a.py").exists())
        self.assertEqual((self.ws / "sub" / "b.py").read_text(encoding="utf-8"), "data\n")
        rt.undo_last(2)
        self.assertEqual((self.ws / "a.py").read_text(encoding="utf-8"), "data\n")
        self.assertFalse((self.ws / "sub" / "b.py").exists())

        with self.assertRaises(ValueError):
            rt.execute("write_file", {"path": "a.py", "content": "x"})
        rt.execute("write_file", {"path": "dir/keep.txt", "content": "k"})
        with self.assertRaises(ValueError):
            rt.execute("delete_file", {"path": "dir"})

    def test_rejected_undo_keeps_files_untouched(self) -> None:
        target = self.ws / "a.py"
        target.write_text("v1\n", encoding="utf-8")
        rt = self._rt()
        rt.execute("edit_file", {"path": "a.py", "old": "v1", "new": "v2"})
        before = target.stat().st_mtime_ns
        denying = Runtime(self.ws, lambda _: False, self.cancel, False)
        denying.changes = rt.changes
        with self.assertRaises(PermissionError):
            denying.undo()
        with self.assertRaises(PermissionError):
            denying.undo_last(1)
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")
        self.assertEqual(target.stat().st_mtime_ns, before)

        ro = Runtime(self.ws, lambda _: True, self.cancel, True)
        with self.assertRaises(PermissionError):
            ro.undo()
        self.assertEqual(target.read_text(encoding="utf-8"), "v2\n")


if __name__ == "__main__":
    unittest.main()
