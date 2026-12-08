from pathlib import Path
from gradelib import design_sources, flow, gate_sim, simulate, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    tb = task / "hidden" / "tb.v"
    rtl = simulate(src, [tb])
    gate = gate_sim(src, "pulse_gen", tb) if rtl["ok"] else {"ok": False, "log": "skipped: RTL simulation failed"}
    f = flow(src, "pulse_gen", 10.0, to="Yosys.Synthesis", timeout=300)
    checks = {"hidden_tb_passes_rtl": rtl["ok"], "hidden_tb_passes_gate_level": gate["ok"], "synthesis_ran": f["ok"],
              "no_latches": f["metrics"].get("design__inferred_latch__count") == 0}
    return verdict(checks, {"rtl": rtl["log"][-200:], "gate": gate["log"][-300:]})
