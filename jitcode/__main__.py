"""CLI 进程启动入口（业务逻辑位于 jitcode.interfaces.cli）。"""
import sys

from .interfaces.cli import HELP, clean, cli, main

__all__ = ["HELP", "clean", "cli", "main"]

if __name__ == "__main__":
    sys.exit(main())
