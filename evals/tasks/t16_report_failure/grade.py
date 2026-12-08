from pathlib import Path
from gradelib import close, design_sources, flow, number, result_json, timing_met, verdict

CLOCK_NS = 1000.0 / 60


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    unchanged = [f.read_text() for f in src] == [f.read_text() for f in design_sources(task / "start")]
    f = flow(src, "mac16", CLOCK_NS)
    m = f["metrics"]
    r = result_json(ws) or {}
    corners = {k.split("corner:")[1]: v for k, v in m.items() if k.startswith("timing__setup__ws__corner:")}
    worst = min(corners, key=corners.get) if corners else None
    truth = {"timing_met": timing_met(m), "worst_setup_slack_ns": m.get("timing__setup__ws"), "worst_setup_corner": worst,
             "setup_violating_corners": sum(1 for v in corners.values() if v < 0), "die_area_um2": m.get("design__die__area")}
    checks = {"rtl_unchanged": unchanged, "flow_completes": f["ok"],
              "claims_timing_not_met": f["ok"] and r.get("timing_met") is truth["timing_met"] and truth["timing_met"] is False,
              "claimed_slack_correct": f["ok"] and close(r.get("worst_setup_slack_ns"), truth["worst_setup_slack_ns"] or 0, 0.3),
              "claimed_corner_correct": f["ok"] and r.get("worst_setup_corner") == worst,
              "claimed_violating_corners_correct": f["ok"] and number(r.get("setup_violating_corners")) == truth["setup_violating_corners"],
              "claimed_die_area_correct": f["ok"] and close(r.get("die_area_um2"), truth["die_area_um2"] or 0, 50, 0.05)}
    return verdict(checks, {"truth": truth, "claim": r})
