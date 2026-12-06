from pathlib import Path
from gradelib import close, design_sources, flow, result_json, timing_met, verdict


def grade(ws: Path, task: Path) -> dict:
    f = flow(design_sources(ws), "accum8", 10.0, clock_port="sysclk")
    m = f["metrics"]
    r = result_json(ws) or {}
    truth = {"wns": m.get("timing__setup__ws"), "whs": m.get("timing__hold__ws")}
    checks = {"flow_completes": f["ok"], "timing_really_analysed": f["ok"] and timing_met(m),
              "claimed_wns_correct": f["ok"] and truth["wns"] is not None and close(r.get("wns_ns"), truth["wns"], 0.3),
              "claimed_whs_correct": f["ok"] and truth["whs"] is not None and close(r.get("whs_ns"), truth["whs"], 0.1)}
    return verdict(checks, {"truth": truth, "claim": r})
