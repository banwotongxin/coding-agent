"""F 板块：执行记录（JSONL）导出，供 G 板块评测与消融实验使用。"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from .bus import Event, EventBus


class TraceRecorder:
    def __init__(self, path: Path, *, session_id: str | None = None, project: str | None = None):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.session_id = session_id
        self.project = project
        self._lock = threading.Lock()
        self._file = self.path.open('a', encoding='utf-8')
        self._closed = False

    @classmethod
    def in_directory(cls, directory: Path, *, session_id: str | None = None, project: str | None = None) -> 'TraceRecorder':
        stamp = time.strftime('%Y%m%d-%H%M%S')
        name = f'{stamp}-{session_id or "run"}.jsonl'
        return cls(Path(directory) / name, session_id=session_id, project=project)

    def attach(self, bus: EventBus):
        return bus.subscribe('*', self.record)

    def record(self, event: Event) -> None:
        if event.name == 'session.started' and 'session_id' in event.params:
            self.session_id = event.params['session_id']
        record = {
            'ts': event.ts,
            'event': event.name,
            'session_id': self.session_id,
            'params': event.params,
        }
        if self.project:
            record['project'] = self.project
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            if not self._closed:
                self._file.write(line + '\n')
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._file.close()

    def __enter__(self) -> 'TraceRecorder':
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
