from pathlib import Path
from gradelib import design_sources, flow, simulate, timing_met, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    sim = simulate(src, [task / "hidden" / "tb.v"])
    checks = {"hidden_tb_passes": sim["ok"]}
    detail = {"sim": sim["log"][-300:]}
    if sim["ok"]:                                   # no point in a flow run of a design that does not work
        f = flow(src, "uart_tx", 20.0)
        checks["flow_completes"] = f["ok"]
        checks["timing_met_50mhz"] = f["ok"] and timing_met(f["metrics"])
        detail["wns_ns"] = f["metrics"].get("timing__setup__ws")
    return verdict(checks, detail)
