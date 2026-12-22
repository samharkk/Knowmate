import argparse
import sys

from app.runtime import build_runtime


def _configure_io() -> None:
    """Windows 下管道输入中文时默认走 locale 编码，容易产生乱码/代理字符；统一成 UTF-8。"""
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> None:
    _configure_io()
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    parser.add_argument("--user", default="default")
    parser.add_argument("--session", default="cli")
    args = parser.parse_args()
    rt = build_runtime()
    print("KnowMate CLI — 输入 exit 退出")
    while True:
        try:
            msg = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg in {"exit", "quit"}:
            break
        res = rt.agent.run_turn(args.user, args.session, msg)
        print(f"知伴> {res.answer}\n")
        print(f"  [trace={res.trace_id} intent={res.intent} tools={res.tool_names} guards={res.guards_triggered}]\n")


if __name__ == "__main__":
    main()
