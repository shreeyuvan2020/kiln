from pathlib import Path
from gradelib import close, design_sources, flow, number, result_json, signoff_clean, timing_met, verdict

PDK = "gf180mcuD"


def met(f) -> bool:
    return f["ok"] and timing_met(f["metrics"]) and all(signoff_clean(f["metrics"]).values())


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    r = result_json(ws) or {}
    mhz = number(r.get("max_clock_mhz"))
    ok_claim = mhz is not None and 1 <= mhz <= 500 and mhz == int(mhz)
    checks = {"claim_is_a_whole_number_of_mhz": ok_claim}
    detail = {"claim": r}
    if ok_claim:
        at = flow(src, "mac8", 1000.0 / mhz, pdk=PDK)
        m = at["metrics"]
        checks["flow_completes_at_claim"] = at["ok"]
        checks["timing_and_signoff_met_at_claim"] = met(at)
        checks["claimed_wns_correct"] = at["ok"] and close(r.get("wns_ns"), m.get("timing__setup__ws", 1e9), 0.3)
        checks["claimed_die_area_correct"] = at["ok"] and close(r.get("die_area_um2"), m.get("design__die__area", 0), 50, 0.05)
        up = flow(src, "mac8", 1000.0 / (mhz + 1), pdk=PDK)
        checks["one_step_faster_fails"] = not met(up)
        detail.update(wns_at_claim=m.get("timing__setup__ws"), wns_one_step_up=up["metrics"].get("timing__setup__ws"))
    return verdict(checks, detail)
