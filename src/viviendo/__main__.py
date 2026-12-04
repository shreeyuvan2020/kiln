"""CLI: `viviendo serve` (MCP over stdio), `viviendo tools`, `viviendo call <tool> '<json args>'`.

Add --vivado-only to leave out the GGUF / test-vector tools (they also drop out by themselves when the
`models` extra is not installed)."""
import argparse
import json
import sys


def _call(name: str, raw: str, vivado_only: bool) -> int:
    from .tools import TOOLS, active_tools

    if name not in active_tools(vivado_only):
        print(json.dumps({"ok": False, "error": f"unknown tool {name!r}; see `viviendo tools`"}))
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
    ap = argparse.ArgumentParser(prog="viviendo", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    flags = argparse.ArgumentParser(add_help=False)
    flags.add_argument("--vivado-only", action="store_true", help="leave out the GGUF / test-vector tools (the name predates the ecp5 toolchain)")
    sub.add_parser("serve", parents=[flags], help="run the MCP server on stdio (default)")
    sub.add_parser("tools", parents=[flags], help="list tools")
    c = sub.add_parser("call", parents=[flags], help="call one tool")
    c.add_argument("tool")
    c.add_argument("args", nargs="?", default="{}", help="JSON object of arguments")
    ns = ap.parse_args(argv)
    vivado_only = getattr(ns, "vivado_only", False)

    if ns.cmd == "tools":
        from .tools import active_tools

        for name, fn in active_tools(vivado_only).items():
            print(f"{name:18} {(fn.__doc__ or '').strip().splitlines()[0]}")
        return 0
    if ns.cmd == "call":
        return _call(ns.tool, ns.args, vivado_only)
    from .server import serve

    serve(vivado_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
