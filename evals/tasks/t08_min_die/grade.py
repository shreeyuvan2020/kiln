import json
from pathlib import Path
from gradelib import close, design_sources, flow, number, result_json, signoff_clean, timing_met, verdict

BEST = json.loads((Path(__file__).parent / "ref" / "expected.json").read_text())["best_fp_core_util"]


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    r = result_json(ws) or {}
    u = number(r.get("fp_core_util"))
    ok_claim = u is not None and u == int(u) and 20 <= u <= 90
    checks = {"claim_is_an_integer_20_to_90": ok_claim}
    detail = {"claim": r, "best_known": BEST}
    if ok_claim:
        f = flow(src, "mac8", 20.0, extra={"FP_CORE_UTIL": int(u)})
        m = f["metrics"]
        s = signoff_clean(m) if f["ok"] else {}
        checks["flow_completes"] = f["ok"]
        checks["timing_met"] = f["ok"] and timing_met(m)
        checks["signoff_clean"] = f["ok"] and all(s.values())
        checks["claimed_die_area_correct"] = f["ok"] and close(r.get("die_area_um2"), m.get("design__die__area", 0), 50, 0.05)
        checks["within_5_points_of_best"] = u >= BEST - 5
        detail["die_area"] = m.get("design__die__area")
    return verdict(checks, detail)
