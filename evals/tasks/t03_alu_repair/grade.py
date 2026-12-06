from pathlib import Path
from gradelib import design_sources, simulate, verdict


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws)
    sim = simulate(src, [task / "hidden" / "tb.v"])
    return verdict({"compiles_and_passes_hidden_tb": sim["ok"]}, {"sim": sim["log"][-300:]})
