from __future__ import annotations

import subprocess
from pathlib import Path


def git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def init_git_repo(ws: Path) -> None:
    assert git(ws, "init").returncode == 0
    assert git(ws, "config", "user.email", "test@example.com").returncode == 0
    assert git(ws, "config", "user.name", "Tester").returncode == 0
