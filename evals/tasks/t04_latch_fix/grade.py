from pathlib import Path
from gradelib import design_sources, flow, simulate, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    sim = simulate(src, [task / "hidden" / "tb.v"])
    syn = flow(src, "cmd_decode", 10.0, clock_port="clk_unused", to="Yosys.Synthesis", timeout=300)
    latches = syn["metrics"].get("design__inferred_latch__count")
    return verdict({"hidden_tb_passes": sim["ok"], "synthesis_ran": syn["ok"], "no_latches": latches == 0},
                   {"latches": latches, "sim": sim["log"][-200:], "flow": syn["log"][-300:] if not syn["ok"] else ""})
