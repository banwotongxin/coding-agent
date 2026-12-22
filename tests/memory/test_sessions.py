import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from jitcode.memory import SCHEMA_VERSION, Store, project_id


class SessionStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / 'proj'
        self.root.mkdir()
        self.other = Path(self._tmp.name) / 'other'
        self.other.mkdir()
        self.db_path = Path(self._tmp.name) / 'memory.sqlite3'

    def tearDown(self):
        self._tmp.cleanup()

    def test_crud_metadata_and_project_isolation(self):
        s1 = Store(self.root, self.db_path)
        s2 = Store(self.other, self.db_path)
        try:
            self.assertEqual(s1.schema_version(), SCHEMA_VERSION)
            s1.save('a', {'dialog': ['修复登录 bug\n更多细节'], 'status': 'finished',
                          'verified': True, 'tokens': 123, 'changes': {'x.py': ['1', '2']}})
            s1.save('b', {'dialog': ['补充测试'], 'status': 'running', 'changes': {}})
            s2.save('a', {'dialog': ['其他项目'], 'status': 'finished', 'changes': {}})

            self.assertTrue(s1.exists('a'))
            self.assertEqual(s1.load('a')['tokens'], 123)
            self.assertEqual(s2.load('a')['dialog'], ['其他项目'])

            items = s1.list_sessions(limit=10)
            self.assertEqual([i['session_id'] for i in items], ['b', 'a'])
            info_a = next(i for i in items if i['session_id'] == 'a')
            self.assertEqual(info_a['title'], '修复登录 bug')
            self.assertEqual(info_a['status'], 'finished')
            self.assertTrue(info_a['verified'])
            self.assertEqual(info_a['changed_files'], 1)
            self.assertGreater(info_a['updated_at'], 0)

            self.assertEqual(s1.recent(), ['b', 'a'])
            self.assertTrue(s1.delete('b'))
            self.assertFalse(s1.delete('b'))
            self.assertFalse(s1.exists('b'))
            with self.assertRaises(ValueError):
                s1.load('b')
        finally:
            s1.close()
            s2.close()

    def test_migrates_legacy_v1_schema_without_data_loss(self):
        pid = project_id(self.root)
        conn = sqlite3.connect(self.db_path)
        conn.executescript('''
            CREATE TABLE sessions (
                id INTEGER PRIMARY KEY, project TEXT, sid TEXT, data TEXT,
                UNIQUE(project, sid)
            );
            CREATE TABLE experience (
                id INTEGER PRIMARY KEY, project TEXT, task TEXT, state TEXT,
                trace TEXT, action TEXT, reward REAL, episode BLOB
            );
        ''')
        conn.execute(
            'INSERT INTO sessions(project, sid, data) VALUES(?, ?, ?)',
            (pid, 'legacy1', json.dumps({'dialog': ['旧会话标题'], 'status': 'finished', 'changes': {}})),
        )
        conn.commit()
        conn.close()

        store = Store(self.root, self.db_path)
        try:
            self.assertEqual(store.schema_version(), SCHEMA_VERSION)
            loaded = store.load('legacy1')
            self.assertEqual(loaded['dialog'], ['旧会话标题'])
            listed = store.list_sessions()
            self.assertEqual(listed[0]['session_id'], 'legacy1')
            self.assertEqual(listed[0]['title'], '旧会话标题')
            # 更新旧会话后元数据应回填
            loaded['status'] = 'interrupted'
            store.save('legacy1', loaded)
            self.assertEqual(store.list_sessions()[0]['status'], 'interrupted')
        finally:
            store.close()

    def test_concurrent_saves_and_reads_are_thread_safe(self):
        store = Store(self.root, self.db_path)
        errors = []

        def writer(idx):
            try:
                for n in range(10):
                    store.save(f's{idx}', {'dialog': [f't{idx}-{n}'], 'status': 'running', 'changes': {}})
                    store.list_sessions()
            except Exception as exc:
                errors.append(exc)

        try:
            threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertEqual(len(store.list_sessions()), 4)
        finally:
            store.close()

    def test_experience_module_still_learns_and_ranks(self):
        store = Store(self.root, ':memory:')
        try:
            history = [{'name': 'search', 'ok': True, 'output': 'found hit'}]
            for _ in range(3):
                store.learn('search bug in app', history, True)
            hints = store.hints('search bug in app', [])
            self.assertIn('search', hints)
            ranked = store.rank('search bug in app', [], [{'name': 'list_dir'}, {'name': 'search'}])
            self.assertEqual(ranked[0]['name'], 'search')
        finally:
            store.close()


if __name__ == '__main__':
    unittest.main()
