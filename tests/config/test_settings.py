import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from jitcode.config import Settings, load_settings


class SettingsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / 'repo'
        self.root.mkdir()
        self.global_cfg = Path(self._tmp.name) / 'global.json'

    def tearDown(self):
        self._tmp.cleanup()

    def test_defaults_when_no_files_exist(self):
        settings = load_settings(self.root, global_path=self.global_cfg)
        self.assertEqual(settings, Settings())

    def test_layering_global_project_env_cli(self):
        self.global_cfg.write_text(json.dumps({
            'steps': 20,
            'tokens': 100000,
            'db_path': '/tmp/global.sqlite3',
            'trace_enabled': False,
        }), encoding='utf-8')
        proj_dir = self.root / '.jitcode'
        proj_dir.mkdir()
        (proj_dir / 'config.json').write_text(json.dumps({
            'steps': 15,
            'learning': False,
        }), encoding='utf-8')

        with mock.patch.dict(os.environ, {'JITCODE_TRACE_DIR': '/tmp/traces'}, clear=False):
            settings = load_settings(
                self.root,
                global_path=self.global_cfg,
                cli_overrides={'steps': 8, 'tokens': None},
            )
        self.assertEqual(settings.steps, 8)          # CLI 覆盖项目和全局
        self.assertEqual(settings.tokens, 100000)    # 全局生效
        self.assertFalse(settings.learning)          # 项目生效
        self.assertEqual(settings.db_path, '/tmp/global.sqlite3')
        self.assertTrue(settings.trace_enabled)
        self.assertEqual(settings.trace_dir, '/tmp/traces')
        self.assertGreaterEqual(len(settings.sources), 3)

    def test_project_config_rejects_sensitive_keys(self):
        proj_dir = self.root / '.jitcode'
        proj_dir.mkdir()
        for key, value in [('db_path', '/etc/passwd'), ('trace_dir', '/tmp/x'), ('OPENAI_API_KEY', 'sk-test')]:
            (proj_dir / 'config.json').write_text(json.dumps({key: value}), encoding='utf-8')
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, '不允许'):
                load_settings(self.root, global_path=self.global_cfg)

    def test_validation_rejects_bad_types_and_ranges(self):
        cases = [
            {'steps': True},
            {'steps': 0},
            {'seconds': 0},
            {'learning': 'yes'},
            {'db_path': ''},
            {'unknown': 1},
        ]
        for payload in cases:
            self.global_cfg.write_text(json.dumps(payload), encoding='utf-8')
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                load_settings(self.root, global_path=self.global_cfg)

    def test_non_object_json_rejected(self):
        self.global_cfg.write_text('[1, 2, 3]', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'JSON 对象'):
            load_settings(self.root, global_path=self.global_cfg)


if __name__ == '__main__':
    unittest.main()
