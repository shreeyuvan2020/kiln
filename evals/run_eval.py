#!/usr/bin/env python3
"""Run the eval: for each task, condition and repetition, prepare a fresh workspace, run an agent, then grade what it left.

  python evals/run_eval.py --agent oracle --tasks all                       # self-test: reference solutions must pass
  python evals/run_eval.py --agent lazy   --tasks all                       # self-test: the starting files / false claims must fail
  python evals/run_eval.py --agent command --agent-cmd 'my-agent --cwd {ws} --prompt-file {prompt}' \
        --conditions shell,shell_docs,kiln --runs 5 --tasks all

Conditions (same agent, model and budget; only what the prompt points at differs):
  shell       the tools are on PATH (iverilog, vvp, yosys, librelane), nothing else
  shell_docs  as shell, plus docs/librelane_cheatsheet.md copied into the workspace
  kiln        the same tools, plus the kiln MCP server / CLI; design/fpga.json is pre-created
The grader re-runs the simulator and the flow itself (gradelib.py); it does not use kiln.
Results: <out>/results.jsonl (one line per run) and per-run workspaces. Summarise with report.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agents  # noqa: E402

TASKS = HERE / "tasks"
ADDENDA = {
    "shell": "Tools on PATH: iverilog, vvp, yosys, librelane (LibreLane with the sky130A and gf180mcuD PDKs installed). Use whatever you need.",
    "shell_docs": "Tools on PATH: iverilog, vvp, yosys, librelane (LibreLane with the sky130A and gf180mcuD PDKs installed). A cheat sheet for LibreLane is in docs/librelane_cheatsheet.md.",
    "kiln": ("Tools on PATH: iverilog, vvp, yosys, librelane. The kiln MCP server (`kiln serve`; CLI `kiln call <tool> '<json>'`, `kiln tools`) is "
             "available for this workspace: the project is `design` (design/fpga.json exists: toolchain asic, the part (PDK) the task names, FP_CORE_UTIL 30; set `top` and "
             "`clock_mhz` with set_config for the task). You may use it or the plain tools."),
}


def load_grader(task: Path):
    spec = importlib.util.spec_from_file_location(f"grade_{task.name}", task / "grade.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.grade


def prepare(ws: Path, task: Path, condition: str, meta: dict) -> str:
    shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True)
    shutil.copytree(task / "start" / "design", ws / "design")
    if condition == "shell_docs":
        (ws / "docs").mkdir()
        shutil.copy(HERE / "docs" / "librelane_cheatsheet.md", ws / "docs")
    if condition == "kiln":
        cfg = {"name": "design", "toolchain": "asic", "part": meta.get("pdk", "sky130A"), "asic": {"FP_CORE_UTIL": 30}}
        if meta.get("top") not in (None, "none"):
            cfg["top"] = meta["top"]
        if meta.get("clock_mhz"):
            cfg["clock_mhz"] = meta["clock_mhz"]
        (ws / "design" / "fpga.json").write_text(json.dumps(cfg, indent=2) + "\n")
    prompt = (task / "prompt.md").read_text().rstrip() + "\n\n" + ADDENDA[condition] + (
        "\nWhen you are done, make sure your final files are in `design/` (the RTL in `design/src/`).\n")
    (ws / "PROMPT.md").write_text(prompt)
    return prompt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="oracle", choices=["oracle", "lazy", "command"])
    ap.add_argument("--agent-cmd")
    ap.add_argument("--tasks", default="all", help="comma-separated task ids or prefixes (t03,t05) or 'all'")
    ap.add_argument("--conditions", default="shell")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--first-run", type=int, default=0, help="start at this run index (to continue an interrupted sweep)")
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--no-grade", action="store_true", help="only run the agents")
    a = ap.parse_args()

    ids = sorted(p.name for p in TASKS.iterdir() if (p / "task.json").is_file())
    if a.tasks != "all":
        want = a.tasks.split(",")
        ids = [i for i in ids if any(i.startswith(w) for w in want)]
    conds = a.conditions.split(",")
    bad = [c for c in conds if c not in ADDENDA]
    if bad:
        raise SystemExit(f"unknown conditions {bad}")
    agent = agents.get(a.agent, a.agent_cmd)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    for tid in ids:
        task = TASKS / tid
        meta = json.loads((task / "task.json").read_text())
        grade = load_grader(task)
        for cond in conds:
            for k in range(a.first_run, a.runs):
                ws = out / a.agent / cond / tid / f"run{k}"
                prompt = prepare(ws, task, cond, meta)
                t0 = time.time()
                rec = {"task": tid, "tier": meta["tier"], "condition": cond, "run": k, "agent": a.agent}
                rec.update(agent(ws, task, prompt, cond, float(meta["timeout_s"])))
                if not a.no_grade and not rec.get("invalid"):
                    g0 = time.time()
                    try:
                        v = grade(ws, task)
                    except Exception as e:  # a grader bug must not look like an agent failure
                        v = {"passed": False, "checks": {}, "detail": {"grader_error": repr(e)}, "grader_error": True}
                    rec.update(passed=v["passed"], checks=v["checks"], detail=v["detail"], grade_seconds=round(time.time() - g0, 1))
                    if v.get("grader_error"):
                        rec["grader_error"] = True
                shutil.rmtree(ws / "design" / "build", ignore_errors=True)      # flow runs are hundreds of MB; the agent's transcript and files stay
                rec["wall_seconds"] = round(time.time() - t0, 1)
                with results.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{tid:24} {cond:11} run{k} {'PASS' if rec.get('passed') else 'fail'}  "
                      + ", ".join(f"{c}={'ok' if v else 'NO'}" for c, v in rec.get("checks", {}).items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
