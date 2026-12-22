import argparse

from app.runtime import build_runtime


def main() -> None:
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
