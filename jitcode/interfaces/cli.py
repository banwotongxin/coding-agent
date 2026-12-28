"""命令行交互式 REPL 与进程参数解析入口。"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

from ..agent import Agent

HELP = "/ask 只读 | /agent 编辑 | /new 新会话 | /sessions 历史 | /resume ID 恢复 | /diff 差异 | /undo 撤销会话编辑 | /exit 退出"
_ALLOWED_ENV_PREFIXES = ("OPENAI_", "LLM_", "EMBEDDING_", "JITCODE_")


def clean(text: Any) -> str:
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", "", str(text))


def load_trusted_env_file(env_path: Path) -> None:
    config: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.removeprefix("export ").partition("=")
        k = key.strip()
        if sep and k.startswith(_ALLOWED_ENV_PREFIXES):
            config[k] = value.strip().strip("\"'")

    if any(k in config for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "LLM_BASE_URL")):
        os.environ["OPENAI_API_KEY"] = config.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
        os.environ["OPENAI_BASE_URL"] = (
            config.get("OPENAI_BASE_URL")
            or config.get("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        )
    if config.get("OPENAI_MODEL") or config.get("LLM_MODEL"):
        os.environ["OPENAI_MODEL"] = config.get("OPENAI_MODEL") or config["LLM_MODEL"]

    for key, val in config.items():
        if key not in {"OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "LLM_BASE_URL", "LLM_MODEL"}:
            os.environ[key] = val


def cli(opts: Any) -> int:
    sid = opts.resume
    readonly = opts.readonly
    streamed = False

    def approve(description: str) -> bool:
        print("\n" + clean(description), flush=True)
        return input("批准本次操作？[y/N] ").strip().lower() == "y"

    def emit(event: str, **data: Any) -> None:
        nonlocal sid, streamed
        if event == "session.started":
            sid = data["session_id"]
            print("会话", sid)
        elif event == "message.delta":
            streamed = True
            print(clean(data["text"]), end="", flush=True)
        elif event == "tool.started":
            streamed = False
            print("\n执行", clean(data["name"]), flush=True)
        elif event == "tool.completed" and not data["ok"]:
            print(clean(data["output"]))

    agent = Agent(opts.root, approve, emit, steps=opts.steps, learning=not opts.no_memory)
    if not opts.prompt:
        print("JitCode |", agent.root, "\n" + HELP)
    while True:
        try:
            text = opts.prompt or input("只读> " if readonly else "编程> ").strip()
            if not text:
                continue
            if text == "/exit":
                return 0
            if text == "/new":
                sid = None
            elif text == "/sessions":
                print(*agent.store.recent(), sep="\n")
            elif text.startswith("/resume "):
                key = text.split(maxsplit=1)[1]
                info = agent.store.load(key)
                sid = key
                print(clean(info["dialog"][-1]))
            elif text in ("/ask", "/agent"):
                readonly = opts.readonly or text == "/ask"
            elif text in ("/diff", "/undo"):
                if not sid:
                    raise ValueError("请先选择会话")
                if text == "/undo" and readonly:
                    raise ValueError("只读模式不能撤销")
                print(clean(agent.change(sid, text == "/undo")) or "没有文件变更")
            elif text.startswith("/"):
                print(HELP)
            else:
                streamed = False
                result = agent.run(text, sid, readonly)
                print("\n" + result.split("\n")[-1] if streamed else clean(result))
            if opts.prompt:
                return 0
        except EOFError:
            return 1 if opts.prompt else 0
        except KeyboardInterrupt:
            print("\n已中断")
            return 130
        except Exception as exc:
            print("任务未完成：", clean(exc), file=sys.stderr)
            if opts.prompt:
                return 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="JitCode 本地编程助手。配置 OPENAI_API_KEY、OPENAI_BASE_URL、OPENAI_MODEL。"
    )
    parser.add_argument("prompt", nargs="?", help="单次任务，省略则进入交互模式")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="工作区路径")
    parser.add_argument("--resume", help="继续指定会话")
    parser.add_argument("--readonly", action="store_true", help="禁止编辑和执行命令")
    parser.add_argument("--no-memory", action="store_true", help="禁用跨任务经验检索和学习，保留会话")
    parser.add_argument("--steps", type=int, default=32, help="最大工具调用次数")
    parser.add_argument("--rpc", action="store_true", help="使用 IDE 通信协议")
    parser.add_argument("--serve-http", action="store_true", help="启动云端就绪的 /v1 REST + SSE HTTP 服务")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP 服务监听地址")
    parser.add_argument("--port", type=int, default=8765, help="HTTP 服务监听端口")
    parser.add_argument("--config", type=Path, help="显式指定全局 JSON 配置文件路径")
    parser.add_argument("--db-path", type=str, help="覆盖 SQLite 数据库路径")
    parser.add_argument("--trace-dir", type=str, help="启用脱敏 JSONL 轨迹导出目录")
    parser.add_argument("--env-file", type=Path, help="显式指定可信的模型配置文件，不自动读取工作区配置")
    args = parser.parse_args()
    if args.env_file:
        try:
            load_trusted_env_file(args.env_file)
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
    if args.serve_http:
        from ..backend import TaskService, create_http_server
        from ..config import ConfigProvider

        provider = ConfigProvider(
            args.root,
            global_path=args.config,
            cli_overrides={
                "steps": args.steps,
                "readonly": True if args.readonly else None,
                "learning": False if args.no_memory else None,
                "db_path": args.db_path,
                "trace_dir": args.trace_dir,
                "trace_enabled": True if args.trace_dir else None,
            },
        )
        service = TaskService(args.root, config_provider=provider)
        server = create_http_server(args.host, args.port, service)
        print(f"JitCode HTTP API listening on http://{args.host}:{args.port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            service.close()
        return 0
    if args.rpc:
        from .rpc_server import serve

        sys.stdin.reconfigure(encoding="utf-8")
        sys.stdout.reconfigure(encoding="utf-8")
        return serve(args)
    try:
        return cli(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
