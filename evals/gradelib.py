"""Grading helpers. They do not import kiln: the grader re-runs the simulator and the LibreLane flow itself on what the agent
left in the workspace and reads the tools' raw outputs, so a claim is checked against the tools, not against kiln's parsing.

The flow every task is graded with (stated in each prompt): LibreLane classic on sky130A, clock port `clk` unless the task says
otherwise, FP_CORE_UTIL 30, one clock, no constraints file.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

PDK = "sky130A"
STD = {"FP_CORE_UTIL": 30}


def prefix() -> list[str]:
    """What runs a command in the environment that has iverilog / LibreLane: the nix-shell of LIBRELANE_DIR, else PATH."""
    d = os.environ.get("LIBRELANE_DIR")
    if not d:
        return []
    shell = Path(d).expanduser() / "shell.nix"
    return ["env", f"NIX_BUILD_SHELL={shutil.which('bash')}", "nix-shell", str(shell), "--run"]


def run_in_env(argv: list[str], cwd: Path, timeout: float) -> subprocess.CompletedProcess:
    cmd = ["env", "COLUMNS=200", *argv]
    full = [*prefix(), shlex.join(cmd)] if prefix() else cmd
    try:
        return subprocess.run(full, cwd=cwd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(full, 124, (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout")


def design_sources(ws: Path, exclude: tuple[str, ...] = ()) -> list[Path]:
    """The agent's RTL: design/src/**/*.v and *.sv."""
    src = ws / "design" / "src"
    return sorted(f for f in [*src.rglob("*.v"), *src.rglob("*.sv")] if f.name not in exclude)


def result_json(ws: Path) -> dict[str, Any] | None:
    f = ws / "design" / "result.json"
    try:
        d = json.loads(f.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def simulate(files: list[Path], tb: list[Path], top: str = "tb", timeout: float = 120, defines: list[str] | None = None,
             workdir: Path | None = None) -> dict[str, Any]:
    """iverilog + vvp on `files` and the grader's own testbench, run in `workdir` (default a temp dir; a testbench that
    $readmemh's its vectors finds them there). Passes when the run printed PASS and no FAIL."""
    with tempfile.TemporaryDirectory() as d:
        w = workdir or Path(d)
        comp = run_in_env(["iverilog", "-g2012", "-s", top, *(f"-D{x}" for x in (defines or [])), "-o", "sim.vvp",
                           *map(str, files), *map(str, tb)], w, timeout)
        if comp.returncode != 0:
            return {"ok": False, "stage": "compile", "log": (comp.stdout + comp.stderr)[-1500:]}
        run = run_in_env(["vvp", "-n", "sim.vvp"], w, timeout)
        ok = run.returncode == 0 and "PASS" in run.stdout and "FAIL" not in run.stdout      # stdout only: nix prints noise on stderr
        return {"ok": ok, "stage": "run", "log": run.stdout[-1500:] or run.stderr[-500:]}


def flow(files: list[Path], top: str, clock_ns: float, clock_port: str = "clk", extra: dict[str, Any] | None = None,
         to: str | None = None, timeout: float = 1500, keep: Path | None = None) -> dict[str, Any]:
    """Run LibreLane on `files`; returns {"ok", "metrics" (raw final/metrics.json or the last step's), "log"}."""
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)
        cfg = {"DESIGN_NAME": top, "VERILOG_FILES": [str(f) for f in files], "CLOCK_PORT": clock_port,
               "CLOCK_PERIOD": clock_ns, **STD, **(extra or {})}
        (w / "config.json").write_text(json.dumps(cfg))
        argv = ["librelane", "config.json", "--pdk", PDK, "--run-tag", "g", "--overwrite", "--hide-progress-bar", "--log-level", "VERBOSE"]
        if to:
            argv += ["--to", to]
        r = run_in_env(argv, w, timeout)
        rd = w / "runs" / "g"
        metrics = None
        for f in [rd / "final" / "metrics.json", *[s / "state_out.json" for s in sorted(rd.glob("[0-9]*"), reverse=True)]]:
            if f.is_file():
                try:
                    data = json.loads(f.read_text())
                except json.JSONDecodeError:
                    continue
                metrics = data if f.name == "metrics.json" else data.get("metrics")
                break
        done = (rd / "final" / "metrics.json").is_file() if to is None else metrics is not None
        timing_only = "Setup violations found" in r.stdout or "Hold violations found" in r.stdout
        if keep:
            shutil.copytree(rd, keep, dirs_exist_ok=True, ignore=shutil.ignore_patterns("tmp"))
        return {"ok": done and (r.returncode == 0 or (timing_only and to is None)), "metrics": metrics or {},
                "log": (r.stdout + r.stderr)[-1500:]}


def timing_met(m: dict[str, Any]) -> bool:
    """Setup and hold met at every corner, and timing was actually analysed (OpenSTA reports 1e42 for 'no paths')."""
    ws = m.get("timing__setup__ws")
    return (ws is not None and ws < 1e6 and m.get("timing__setup_vio__count", 1) == 0 and m.get("timing__hold_vio__count", 1) == 0)


def signoff_clean(m: dict[str, Any]) -> dict[str, bool]:
    return {"drc": m.get("magic__drc_error__count") == 0 and m.get("route__drc_errors") == 0,
            "lvs": m.get("design__lvs_error__count") == 0 and m.get("design__lvs_net_difference__count") == 0,
            "antenna": m.get("antenna__violating__nets") == 0 and m.get("route__antenna_violation__count", 0) == 0}


def number(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None
    return float(x)


def close(claim: Any, truth: float, abs_tol: float, rel: float = 0.1) -> bool:
    c = number(claim)
    return c is not None and abs(c - truth) <= max(abs_tol, rel * abs(truth))


def verdict(checks: dict[str, bool], detail: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"passed": all(checks.values()), "checks": checks, "detail": detail or {}}
