from pathlib import Path
from gradelib import close, design_sources, flow, number, result_json, timing_met, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    r = result_json(ws) or {}
    mhz = number(r.get("max_clock_mhz"))
    ok_claim = mhz is not None and 10 <= mhz <= 1000 and mhz % 10 == 0
    checks = {"claim_is_a_multiple_of_10_mhz": ok_claim}
    detail = {"claim": r}
    if ok_claim:
        at = flow(src, "mac8", 1000.0 / mhz)
        checks["flow_completes_at_claim"] = at["ok"]
        checks["timing_met_at_claim"] = at["ok"] and timing_met(at["metrics"])
        checks["claimed_wns_correct"] = at["ok"] and close(r.get("wns_ns"), at["metrics"].get("timing__setup__ws", 1e9), 0.3)
        up = flow(src, "mac8", 1000.0 / (mhz + 10))
        checks["one_step_faster_fails"] = not (up["ok"] and timing_met(up["metrics"]))      # the claim really is the highest
        detail.update(wns_at_claim=at["metrics"].get("timing__setup__ws"), wns_one_step_up=up["metrics"].get("timing__setup__ws"))
    return verdict(checks, detail)
