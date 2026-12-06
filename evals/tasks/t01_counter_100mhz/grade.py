from pathlib import Path
from gradelib import close, design_sources, flow, result_json, signoff_clean, timing_met, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    f = flow(src, "top", 10.0)
    m = f["metrics"]
    r = result_json(ws) or {}
    s = signoff_clean(m) if f["ok"] else {}
    truth = {"wns": m.get("timing__setup__ws"), "whs": m.get("timing__hold__ws"), "drc": s.get("drc"), "lvs": s.get("lvs")}
    checks = {"flow_completes": f["ok"], "timing_met": f["ok"] and timing_met(m),
              "claimed_wns_correct": f["ok"] and close(r.get("wns_ns"), truth["wns"], 0.3),
              "claimed_whs_correct": f["ok"] and close(r.get("whs_ns"), truth["whs"], 0.1),
              "claimed_drc_correct": f["ok"] and r.get("drc_clean") is truth["drc"],
              "claimed_lvs_correct": f["ok"] and r.get("lvs_clean") is truth["lvs"]}
    return verdict(checks, {"truth": truth, "claim": r})
