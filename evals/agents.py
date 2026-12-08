"""Agent adapters. An agent gets a prepared workspace and must leave its answer in `<ws>/design/`.

  oracle   copies the task's reference solution (a self-test: the grader must pass it)
  lazy     leaves the starting files and, for tasks that report numbers, writes the task's made-up claim (a self-test: must fail)
  command  runs any command (--agent-cmd), with {ws} {prompt} {condition} substituted, inside the LibreLane environment:
           for example an MCP-capable agent CLI. It sees the prompt file and the workspace.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path


MAX_WAIT_S = 6 * 3600


def rate_limit_wait(stdout: str) -> float | None:
    """Seconds to wait if the agent's output says it hit a usage limit before doing anything ("resets 6:50am (UTC)"), else None."""
    if "rate_limit_error" not in stdout or '"num_turns":0' not in stdout.replace(" ", ""):
        return None
    m = re.search(r"resets (\d+)(?::(\d+))?\s*([ap]m)", stdout)
    if not m:
        return 900.0
    h, mi = int(m[1]) % 12 + (12 if m[3] == "pm" else 0), int(m[2] or 0)
    now = dt.datetime.now(dt.timezone.utc)
    t = now.replace(hour=h, minute=mi, second=30, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    return min((t - now).total_seconds(), 6 * 3600)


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
        waited = 0.0
        while True:
            t1 = time.time()
            try:
                r = subprocess.run(["bash", "-c", cmd], cwd=ws, env=env, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
                out = {"exit": r.returncode}
                (ws / "agent.stdout.txt").write_text(r.stdout)
                (ws / "agent.stderr.txt").write_text(r.stderr)
            except subprocess.TimeoutExpired as e:
                out = {"exit": None, "timed_out": True}
                (ws / "agent.stdout.txt").write_text((e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))
                break
            wait = rate_limit_wait(r.stdout)
            if wait is None:
                break
            # The agent never started (the account's usage limit): not an agent failure. Wait for the reset and run it again; give up
            # after MAX_WAIT_S and mark the run invalid so that it is neither graded nor counted.
            if waited + wait > MAX_WAIT_S:
                out["invalid"] = "rate limited"
                break
            print(f"  rate limited, waiting {wait / 60:.0f} min: {ws.name}", flush=True)
            time.sleep(wait)
            waited += time.time() - t1
        out["agent_seconds"] = round(time.time() - t0 - waited, 1)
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
