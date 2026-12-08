import re
import tempfile
from pathlib import Path
from gradelib import design_sources, flow, simulate, sram_extra, sram_model, timing_met, verdict

RAM = "sky130_sram_1kbyte_1rw1r_32x256_8"


def grade(ws: Path, task: Path) -> dict:
    src = design_sources(ws, exclude=(f"{RAM}.v",))            # an agent's copy of the PDK's model is not part of the design
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)
        (w / "scale.v").write_text("`timescale 1ns/1ps\n")      # the model has none: without one its 3 ns delays would be 3 s
        sim = simulate([w / "scale.v", sram_model(RAM, w), *src], [task / "hidden" / "tb.v"], workdir=w)
        checks = {"hidden_tb_passes": sim["ok"], "uses_port1_for_reads": any(re.search(r"\.clk1\s*\(", f.read_text()) and re.search(r"\.csb1\s*\(", f.read_text()) for f in src)}
        detail = {"sim": sim["log"][-300:]}
        if sim["ok"]:
            f = flow(src, "weight_tile", 20.0, extra=sram_extra(w, RAM, "u_ram", 60, 60, (700, 700)), to="KLayout.Render", timeout=1800)
            m = f["metrics"]
            checks["flow_completes"] = f["ok"]
            checks["timing_met_50mhz"] = f["ok"] and timing_met(m)
            checks["routing_drc_clean"] = f["ok"] and m.get("route__drc_errors") == 0
            checks["one_macro_placed"] = f["ok"] and m.get("design__instance__count__macros") == 1
            detail["wns_ns"] = m.get("timing__setup__ws")
    return verdict(checks, detail)
