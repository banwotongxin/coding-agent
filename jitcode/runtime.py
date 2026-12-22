"""本地工具。文件接口限制在工作区内；获批的外部命令不是沙箱。"""
import difflib
import json
import os
import signal
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path, PureWindowsPath


_LIMIT = 2 * 1024 * 1024
_PRIVATE = ('.git', '.ssh', '.aws', '.gnupg', '.azure', '.kube', '.env*', '*.env',
            '.netrc', '.npmrc', '.pypirc', '.git-credentials', 'id_rsa*', 'id_ed25519*',
            'id_ecdsa*', 'id_dsa*', '*secret*', '*credential*', '*.pem', '*.key',
            '*.p12', '*.pfx', '*.jks', '*.keystore', '.jitcode')
_READ = {'list_dir', 'read_file', 'search'}
_SPECS = {
    'list_dir': ('列出目录的直接子项，默认项目根目录', '', 'path'),
    'search': ('在文件或目录中逐行搜索字面文本，最多 200 条', 'query', 'path'),
    'read_file': ('读取 UTF-8 原文，start/end 为从 1 起的闭区间行号', 'path', 'start end'),
    'edit_file': ('审批后精确替换唯一一处非空 old', 'path old new', ''),
    'write_file': ('审批后新建 UTF-8 文件，不覆盖', 'path content', ''),
    'run_command': ('每次审批后非沙箱执行 argv，timeout 单位秒，默认 120', 'argv', 'timeout'),
    'run_tests': ('每次审批后非沙箱运行真实测试，timeout 单位秒，默认 120', 'argv', 'timeout'),
    'git_diff': ('审批后非沙箱执行 git diff，查看未暂存改动', '', 'path'),
}


def _tool(name):
    description, required, optional = _SPECS[name]
    fields = {}
    for key in (required + ' ' + optional).split():
        if key == 'argv':
            fields[key] = dict(type='array', items=dict(type='string'), minItems=1)
        elif key in ('start', 'end', 'timeout'):
            fields[key] = dict(type='integer', minimum=1)
        else:
            fields[key] = dict(type='string')
    params = dict(type='object', properties=fields, required=required.split(), additionalProperties=False)
    return dict(type='function', function=dict(name=name, description=description, parameters=params))


def _patch(path, before, after):
    src = '/dev/null' if before is None else 'a/' + path
    dst = '/dev/null' if after is None else 'b/' + path
    lines = difflib.unified_diff((before or '').splitlines(True), (after or '').splitlines(True), src, dst)
    return ''.join(s if s.endswith('\n') else s + '\n\\ No newline at end of file\n' for s in lines) or (
        f'--- {src}\n+++ {dst}\n' if before != after else '')


class Runtime:
    def __init__(self, root: Path, approve: Callable[[str], bool], cancel: threading.Event, readonly: bool):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(root)
        self.approve, self.cancel, self.readonly = approve, cancel, readonly
        self.changes: dict[str, list[str | None]] = {}
        self.tools = [_tool(n) for n in _SPECS if not readonly or n in _READ]

    def _check(self):
        if self.cancel.is_set():
            raise InterruptedError('已取消')

    def _confirm(self, description):
        self._check()
        if self.readonly or not self.approve(description):
            raise PermissionError('只读或未获批准')
        self._check()

    def execute(self, name: str, args: dict) -> dict:
        self._check()
        if name not in _SPECS or (self.readonly and name not in _READ):
            raise PermissionError('未知工具或只读模式禁止此操作')
        schema = _tool(name)['function']['parameters']
        if not set(schema['required']) <= args.keys() <= schema['properties'].keys():
            raise ValueError('缺少参数或存在未知参数')
        for key, value in args.items():
            kind = schema['properties'][key]['type']
            if kind == 'array':
                if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
                    raise ValueError('argv 必须是非空字符串数组')
            elif kind == 'integer':
                if type(value) is not int or value < 1:
                    raise ValueError(f'{key} 必须是正整数')
            elif not isinstance(value, str):
                raise TypeError(f'{key} 必须是字符串')
        if name in ('run_command', 'run_tests'):
            return self._run(name, **args)
        if name == 'git_diff':
            path = self._relative(self._path(args.get('path', '.')))
            argv = ['git', '--no-pager', 'diff', '--no-ext-diff', '--no-textconv', '--no-renames',
                    '--', '.' if path == '.' else ':(literal)' + path]
            for pattern in _PRIVATE:
                argv.extend(':(exclude,icase,glob)**/' + pattern + suffix for suffix in ('', '/**'))
            return self._run(name, argv)
        output = getattr(self, '_' + name)(**args)
        return {'ok': True, 'output': output}

    def _relative(self, p):
        return p.relative_to(self.root).as_posix()

    def _path(self, path):
        if not path or PureWindowsPath(path).anchor or ':' in path or '\x00' in path:
            raise PermissionError('仅接受项目相对路径')
        p = self.root
        for part in Path(path).parts:
            if (part.endswith((' ', '.')) or '\\' in part or any(ord(c) < 32 for c in part)
                    or any(fnmatchcase(part.casefold(), pat) for pat in _PRIVATE)
                    or os.name == 'nt' and ('~' in part or PureWindowsPath(part).is_reserved())):
                raise PermissionError('禁止访问受保护路径')
            p /= part
            try:
                info = p.lstat()
            except FileNotFoundError:
                continue
            if (getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
                raise PermissionError('禁止链接或特殊文件')
        resolved = p.resolve()
        if resolved != p or not resolved.is_relative_to(self.root):
            raise PermissionError('路径越界或包含链接')
        return resolved

    def _children(self, base):
        for p in sorted(base.iterdir()):
            self._check()
            try:
                yield self._path(self._relative(p))
            except (OSError, ValueError):
                continue

    def _list_dir(self, path='.'):
        return '\n'.join(p.name + ('/' if p.is_dir() else '') for p in self._children(self._path(path)))

    @staticmethod
    def _text(p):
        with p.open('rb') as f:
            data = f.read(_LIMIT + 1)
        if len(data) > _LIMIT or b'\0' in data:
            raise ValueError('仅支持不超过 2 MiB 的文本文件')
        return data.decode('utf-8')

    def _read_file(self, path, start=1, end=None):
        if end is not None and end < start:
            raise ValueError('end 小于 start')
        return ''.join(self._text(self._path(path)).splitlines(True)[start - 1:end])

    def _search(self, query, path='.'):
        if not query:
            raise ValueError('搜索文本不能为空')
        pending, hits = [self._path(path)], []
        while pending:
            self._check()
            p = pending.pop()
            if p.is_dir():
                if p.name not in ('__pycache__', 'node_modules', '.venv'):
                    pending.extend(reversed(list(self._children(p))))
                continue
            try:
                text = self._text(p)
            except (OSError, ValueError):
                continue
            for i, line in enumerate(text.splitlines(), 1):
                if query in line:
                    hits.append(f'{self._relative(p)}:{i}:{line[:500]}')
                    if len(hits) == 200:
                        return '\n'.join(hits)
        return '\n'.join(hits)

    def _verify(self, path, expected):
        p = self._path(path)
        if (p.exists() if expected is None else not p.is_file() or self._text(p) != expected):
            raise RuntimeError(f'冲突，拒绝覆盖用户改动：{path}')
        return p

    def _apply(self, path, before, after):
        p = self._verify(path, before)
        if after is None:
            p.unlink()
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        f = tempfile.NamedTemporaryFile(dir=p.parent, delete=False)
        tmp = Path(f.name)
        try:
            with f:
                f.write(after.encode('utf-8'))
            if before is not None:
                tmp.chmod(stat.S_IMODE(p.stat().st_mode) & 0o777)
            self._verify(path, before)
            if before is None:
                os.link(tmp, p)  # 目标已存在时原子失败
            else:
                tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)

    def _save(self, path, before, after):
        if '\0' in after or len(after.encode('utf-8')) > _LIMIT or before == after:
            raise ValueError('内容无变化、含 NUL 或超过 2 MiB')
        original, expected = self.changes.get(path, [before, before])
        if expected != before:
            raise RuntimeError(f'文件已被外部修改：{path}')
        preview = _patch(path, before, after)
        self._confirm('批准写入？\n' + preview)
        self._apply(path, before, after)
        if original == after:
            self.changes.pop(path, None)
        else:
            self.changes[path] = [original, after]
        return preview

    def _write_file(self, path, content):
        return self._save(self._relative(self._verify(path, None)), None, content)

    def _edit_file(self, path, old, new):
        p = self._path(path)
        text = self._text(p)
        if not old or text.find(old) < 0 or text.find(old) != text.rfind(old):
            raise ValueError('old 必须非空且精确匹配唯一一处')
        return self._save(self._relative(p), text, text.replace(old, new, 1))

    def diff(self) -> str:
        return ''.join(_patch(path, *pair) for path, pair in self.changes.items())

    def undo(self) -> str:
        if self.readonly:
            raise PermissionError('只读模式禁止撤销')
        items = [(path, final, original) for path, (original, final) in self.changes.items()]
        if not items:
            return '没有可撤销的改动'
        for path, final, _ in items:
            self._verify(path, final)
        self._confirm('批准撤销？\n' + ''.join(_patch(*item) for item in items))
        for path, final, _ in items:
            self._verify(path, final)
        for item in items:
            self._apply(*item)
            del self.changes[item[0]]
        return f'已撤销 {len(items)} 个文件的改动'

    @staticmethod
    def _kill_tree(proc):
        try:
            if os.name == 'nt':
                kill = Path(os.environ['SystemRoot']) / 'System32' / 'taskkill.exe'
                subprocess.run([kill, '/PID', str(proc.pid), '/T', '/F'], timeout=5,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()

    def _run(self, name, argv, timeout=120):
        argv = list(argv)
        if not argv[0].strip() or any('\0' in arg for arg in argv) or timeout > 3600:
            raise ValueError('命令无效或超时超过 3600 秒')
        self._confirm(f'{name} 非沙箱执行，可访问项目外文件和网络，副作用不能自动撤销。\n'
                      f'目录：{self.root}，超时：{timeout} 秒\nargv: {json.dumps(argv, ensure_ascii=False)}')
        env = {k: v for k, v in os.environ.items() if not k.upper().endswith(('_KEY', '_TOKEN', '_SECRET', '_PASSWORD'))}
        proc = subprocess.Popen(argv, cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, shell=False, start_new_session=os.name != 'nt')
        data = bytearray()

        def drain():
            with proc.stdout as stream:
                while chunk := stream.read1(65536):
                    data.extend(chunk[:max(0, 65537 - len(data))])

        reader = threading.Thread(target=drain, daemon=True)
        deadline = time.monotonic() + timeout
        reason = ''
        try:
            reader.start()
            while proc.poll() is None or reader.is_alive():
                if self.cancel.is_set() or time.monotonic() >= deadline:
                    reason = '已取消' if self.cancel.is_set() else '执行超时'
                    self._kill_tree(proc)
                    reader.join(1)
                    break
                self.cancel.wait(0.05)
        except BaseException:
            self._kill_tree(proc)
            raise
        output = data[:65536].decode('utf-8', errors='replace')
        if len(data) > 65536:
            output += '\n[输出已截断]'
        if reason:
            output = reason + '\n' + output
        return dict(ok=not reason and proc.returncode == 0, output=output, exit_code=proc.returncode)
