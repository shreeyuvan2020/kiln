"""CLI: `vivado-llm serve` (MCP over stdio), `vivado-llm tools`, `vivado-llm call <tool> '<json args>'`."""
import argparse
import json
import sys


def _call(name: str, raw: str) -> int:
    from .tools import TOOLS

    if name not in TOOLS:
        print(json.dumps({"ok": False, "error": f"unknown tool {name!r}; see `vivado-llm tools`"}))
        return 2
    try:
        args = json.loads(raw)
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        result = TOOLS[name](**args)
    except (ValueError, TypeError) as e:
        print(json.dumps({"ok": False, "error": f"bad arguments: {e}"}))
        return 2
    while result.get("status") == "running":  # a CLI process must wait for its own jobs
        result = TOOLS["job_status"](result["job_id"], wait_seconds=30)
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vivado-llm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("serve", help="run the MCP server on stdio (default)")
    sub.add_parser("tools", help="list tools")
    c = sub.add_parser("call", help="call one tool")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}", help="JSON object of arguments")
    ns = ap.parse_args(argv)

    if ns.cmd == "tools":
        from .tools import TOOLS

        for name, fn in TOOLS.items():
            print(f"{name:18} {(fn.__doc__ or '').strip().splitlines()[0]}")
        return 0
    if ns.cmd == "call":
        return _call(ns.tool, ns.args)
    from .server import serve

    serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
