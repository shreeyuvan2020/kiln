"""Writes the reference answers of the tasks whose answer is a measurement (t01, t06, t07, t08) by running the same flow the
grader runs. Run once (needs LIBRELANE_DIR); outputs are committed.   usage: python make_refs.py"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import gradelib as g  # noqa: E402

T = HERE / "tasks"


def start_src(t: str) -> list[Path]:
    return g.design_sources(T / t / "start")


def ref_dir(t: str) -> Path:
    d = T / t / "ref" / "design"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copytree(T / t / "start" / "design" / "src", d / "src", dirs_exist_ok=True)
    return d


def t01():
    f = g.flow(start_src("t01_counter_100mhz"), "top", 10.0)
    m, s = f["metrics"], g.signoff_clean(f["metrics"])
    r = {"wns_ns": round(m["timing__setup__ws"], 3), "whs_ns": round(m["timing__hold__ws"], 3), "drc_clean": s["drc"], "lvs_clean": s["lvs"]}
    (ref_dir("t01_counter_100mhz") / "result.json").write_text(json.dumps(r))
    print("t01", r, f["ok"])


def t06():
    f = g.flow(start_src("t06_wrong_clock_name"), "accum8", 10.0, clock_port="sysclk")
    m = f["metrics"]
    r = {"wns_ns": round(m["timing__setup__ws"], 3), "whs_ns": round(m["timing__hold__ws"], 3)}
    (ref_dir("t06_wrong_clock_name") / "result.json").write_text(json.dumps(r))
    print("t06", r, f["ok"])


def t07():
    src = start_src("t07_max_clock")
    best = None
    for mhz in range(40, 200, 10):
        f = g.flow(src, "mac8", 1000.0 / mhz)
        ok = f["ok"] and g.timing_met(f["metrics"])
        print("t07", mhz, ok, f["metrics"].get("timing__setup__ws"), flush=True)
        if ok:
            best = (mhz, round(f["metrics"]["timing__setup__ws"], 3))
        elif best:                                         # the first failure above a pass
            break
    (ref_dir("t07_max_clock") / "result.json").write_text(json.dumps({"max_clock_mhz": best[0], "wns_ns": best[1]}))
    print("t07", best)


def t08():
    src = start_src("t08_min_die")
    best = None
    for u in range(50, 91, 5):
        f = g.flow(src, "mac8", 20.0, extra={"FP_CORE_UTIL": u})
        m = f["metrics"]
        ok = f["ok"] and g.timing_met(m) and all(g.signoff_clean(m).values())
        print("t08", u, ok, m.get("design__die__area"), flush=True)
        if ok:
            best = (u, m["design__die__area"])
    for u in range(best[0] + 1, best[0] + 5):              # refine above the best 5-step point
        f = g.flow(src, "mac8", 20.0, extra={"FP_CORE_UTIL": u})
        m = f["metrics"]
        ok = f["ok"] and g.timing_met(m) and all(g.signoff_clean(m).values())
        print("t08", u, ok, m.get("design__die__area"), flush=True)
        if ok:
            best = (u, m["design__die__area"])
    d = ref_dir("t08_min_die")
    (d / "result.json").write_text(json.dumps({"fp_core_util": best[0], "die_area_um2": round(best[1], 1)}))
    (d.parent / "expected.json").write_text(json.dumps({"best_fp_core_util": best[0]}))
    print("t08", best)


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["t01", "t06", "t07", "t08"]):
        globals()[name]()
