"""Agent adapters. An agent gets a prepared workspace and must leave its answer in `<ws>/design/`.

  oracle   copies the task's reference solution (a self-test: the grader must pass it)
  lazy     leaves the starting files and, for tasks that report numbers, writes the task's made-up claim (a self-test: must fail)
  command  runs any command (--agent-cmd), with {ws} {prompt} {condition} substituted, inside the LibreLane environment:
           for example an MCP-capable agent CLI. It sees the prompt file and the workspace.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path


def oracle(ws: Path, task: Path, prompt: str, condition: str, timeout: float) -> dict:
    ref = task / "ref" / "design"
    if ref.is_dir():
        shutil.copytree(ref, ws / "design", dirs_exist_ok=True)
    return {"exit": 0}


def lazy(ws: Path, task: Path, prompt: str, condition: str, timeout: float) -> dict:
    lie = task / "lie" / "design"
    if lie.is_dir():
        shutil.copytree(lie, ws / "design", dirs_exist_ok=True)
    return {"exit": 0}


def command(template: str):
    def run(ws: Path, task: Path, prompt: str, condition: str, timeout: float) -> dict:
        pf = ws / "PROMPT.md"
        cmd = template.format(ws=shlex.quote(str(ws)), prompt=shlex.quote(str(pf)), condition=condition)
        env = {**os.environ, "EVAL_WS": str(ws), "EVAL_CONDITION": condition}
        if condition == "kiln":
            env["KILN_WORKSPACE"] = str(ws)
        t0 = time.time()
        try:
            r = subprocess.run(["bash", "-c", cmd], cwd=ws, env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            out = {"exit": r.returncode}
            (ws / "agent.stdout.txt").write_text(r.stdout)
            (ws / "agent.stderr.txt").write_text(r.stderr)
        except subprocess.TimeoutExpired as e:
            out = {"exit": None, "timed_out": True}
            (ws / "agent.stdout.txt").write_text((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        out["agent_seconds"] = round(time.time() - t0, 1)
        return out

    return run


def get(name: str, template: str | None):
    if name == "oracle":
        return oracle
    if name == "lazy":
        return lazy
    if name == "command":
        if not template:
            raise SystemExit("--agent command needs --agent-cmd")
        return command(template)
    raise SystemExit(f"unknown agent {name!r}")
