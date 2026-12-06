import shutil
import tempfile
from pathlib import Path
from gradelib import design_sources, flow, simulate, timing_met, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    with tempfile.TemporaryDirectory() as d:
        for n in ("acc.hex", "mult.hex", "shift.hex", "exp.hex"):
            shutil.copy(task / "hidden" / n, d)
        sim = simulate(src, [task / "hidden" / "tb.v"], workdir=Path(d))
    checks = {"hidden_tb_passes": sim["ok"]}
    detail = {"sim": sim["log"][-300:]}
    if sim["ok"]:
        f = flow(src, "requant", 30.0)
        checks["flow_completes"] = f["ok"]
        checks["timing_met_30ns"] = f["ok"] and timing_met(f["metrics"])
        detail["wns_ns"] = f["metrics"].get("timing__setup__ws")
    return verdict(checks, detail)
