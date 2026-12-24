"""终端管家：子进程启动、增量 UTF-8 防乱码读取、关键报错行抢救、超时与进程树强杀。"""
from __future__ import annotations

import codecs
import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

KEY_LINE_RE = re.compile(
    r"(?i)(traceback|assertionerror|\bassert\b|expected[^\n]{0,80}(?:got|actual)|\bfailed\b|\berror\b"
    r"|exception|(?:^|[\s:])[A-Za-z0-9_./\\-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|rb|php|cs|cpp|c|h):\d{1,5})"
)
_KEY_LINE_RE = KEY_LINE_RE
OUTPUT_LIMIT = 65_536


@dataclass(frozen=True)
class RunResult:
    ok: bool
    exit_code: int | None
    output: str
    truncated: bool
    stream_highlights: str = ""


def _win32_kernel32():
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateJobObject.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel32.TerminateProcess.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return ctypes, wintypes, kernel32


def _kill_windows_tree(root_pid: int, job: object | None = None) -> None:
    """使用 Job Object + Toolhelp32 内核快照毫秒级强杀进程树并同步等待句柄释放（规避 taskkill WMI 阻塞）。"""
    ctypes, wintypes, kernel32 = _win32_kernel32()
    if job:
        try:
            kernel32.TerminateJobObject(wintypes.HANDLE(int(job)), 1)
        except Exception:
            pass

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", wintypes.LONG),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL

    children_map: dict[int, list[int]] = {}
    invalid_handle = ctypes.c_void_p(-1).value
    snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if snap and snap != invalid_handle:
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            if kernel32.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    children_map.setdefault(int(entry.th32ParentProcessID), []).append(
                        int(entry.th32ProcessID)
                    )
                    if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            kernel32.CloseHandle(snap)

    targets: list[int] = []
    stack = [int(root_pid)]
    seen: set[int] = set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        targets.append(pid)
        stack.extend(children_map.get(pid, ()))

    # 打开进程句柄（PROCESS_TERMINATE | SYNCHRONIZE），自底向上终止并等待内核释放目录锁
    access = 0x0001 | 0x00100000
    handles = []
    for pid in reversed(targets):
        handle = kernel32.OpenProcess(access, False, pid)
        if handle:
            kernel32.TerminateProcess(handle, 1)
            handles.append(handle)
    for handle in handles:
        try:
            kernel32.WaitForSingleObject(handle, 1000)
        finally:
            kernel32.CloseHandle(handle)


def _kill_tree(proc: subprocess.Popen, job: object | None = None) -> None:
    try:
        if os.name == "nt":
            _kill_windows_tree(proc.pid, job)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def _assign_windows_job(proc: subprocess.Popen) -> int | None:
    """尽力将子进程绑定到关闭即杀 Job Object，失败时安全回退 Toolhelp32 进程树清理。"""
    if os.name != "nt":
        return None
    try:
        ctypes, wintypes, kernel32 = _win32_kernel32()
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return None
        handle = getattr(proc, "_handle", None)
        if not handle or not kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(int(handle))):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_windows_job(job: object | None) -> None:
    if os.name != "nt" or job is None:
        return
    try:
        _, wintypes, kernel32 = _win32_kernel32()
        kernel32.CloseHandle(wintypes.HANDLE(int(job)))  # type: ignore[arg-type]
    except Exception:
        pass


def decode_prefix(data: bytes, limit: int = OUTPUT_LIMIT) -> str:
    """安全解码截断前缀：使用增量解码器避免在汉字中间截断产生 U+FFFD。"""
    head = data[:limit]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    return decoder.decode(head, final=False)


def run_process(
    argv: list[str] | tuple[str, ...],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
    cancel: threading.Event,
    name: str = "run_command",
    preexec_fn=None,
) -> RunResult:
    """以 shell=False 运行命令，实时抽水输出并处理超时/取消。"""
    args = list(argv)
    if not args or not args[0].strip() or any("\0" in arg for arg in args) or timeout_sec > 3600:
        raise ValueError("命令无效或超时超过 3600 秒")
    if cancel.is_set():
        raise InterruptedError("已取消")
    proc = subprocess.Popen(
        args,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
        start_new_session=os.name != "nt",
        preexec_fn=preexec_fn if os.name != "nt" else None,
    )
    job = _assign_windows_job(proc)
    data = bytearray()
    pending = bytearray()
    recent: deque[str] = deque(maxlen=3)
    key_lines: list[str] = []
    seen_key_lines: set[str] = set()

    def remember(raw: bytes) -> None:
        line = raw.decode("utf-8", errors="replace").strip()[:1200]
        if not line:
            return
        if KEY_LINE_RE.search(line):
            for context_line in recent:
                if context_line not in seen_key_lines:
                    seen_key_lines.add(context_line)
                    key_lines.append(context_line)
            if line not in seen_key_lines:
                seen_key_lines.add(line)
                key_lines.append(line)
            if len(key_lines) > 200:
                del key_lines[:-200]
            recent.clear()
        else:
            recent.append(line)

    def drain() -> None:
        assert proc.stdout is not None
        with proc.stdout as stream:
            while chunk := stream.read1(65536):
                data.extend(chunk[: max(0, OUTPUT_LIMIT + 1 - len(data))])
                pending.extend(chunk)
                while b"\n" in pending:
                    raw, rest = pending.split(b"\n", 1)
                    pending[:] = rest
                    remember(bytes(raw))
                if len(pending) > 1_048_576:
                    remember(bytes(pending))
                    pending.clear()

    reader = threading.Thread(target=drain, daemon=True)
    deadline = time.monotonic() + timeout_sec
    timed_out = False
    try:
        reader.start()
        while proc.poll() is None or reader.is_alive():
            if cancel.is_set():
                _kill_tree(proc, job)
                reader.join(1)
                raise InterruptedError("已取消")
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_tree(proc, job)
                reader.join(1)
                break
            cancel.wait(0.05)
    except BaseException:
        if proc.poll() is None:
            _kill_tree(proc, job)
        raise
    finally:
        _close_windows_job(job)
    reader.join(1)
    if pending:
        remember(bytes(pending))
    output = decode_prefix(bytes(data))
    truncated = len(data) > OUTPUT_LIMIT
    if truncated:
        output += "\n[输出已截断]"
    if timed_out:
        output = "执行超时\n" + output
    result = RunResult(
        ok=not timed_out and proc.returncode == 0,
        exit_code=proc.returncode,
        output=output,
        truncated=truncated or timed_out,
    )
    if truncated and key_lines:
        highlight_text = "\n".join(key_lines[-80:])[:8000]
        result = RunResult(
            ok=result.ok,
            exit_code=result.exit_code,
            output=result.output,
            truncated=result.truncated,
            stream_highlights=highlight_text,
        )
    return result


def evidence_items(name: str, result: RunResult) -> list[dict]:
    if not result.stream_highlights:
        return []
    return [{
        "kind": "stream_key_lines",
        "priority": 1,
        "required": name == "run_tests" and result.exit_code != 0,
        "text": result.stream_highlights,
    }]
