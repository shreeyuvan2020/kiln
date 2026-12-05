"""The asic backend (LibreLane, sky130A): parsers on LibreLane's own outputs, config rules, and, when LibreLane is
installed (LIBRELANE_DIR or `librelane` on PATH), the real flow end to end."""
import json
import os
import shutil
from pathlib import Path

import pytest

from kiln import asic, config, tools

needs_librelane = pytest.mark.skipif(
    not (os.environ.get("LIBRELANE_DIR") or shutil.which("librelane")),
    reason="needs LibreLane (set LIBRELANE_DIR to a clone, or put librelane on PATH)")

# keys and shapes as in a sky130A run's final/metrics.json (LibreLane 3.0)
METRICS = {
    "design__die__area": 2657.62, "design__core__area": 1252.45, "design__io": 13,
    "design__instance__count__stdcell": 71, "design__instance__area__stdcell": 690.662,
    "design__instance__utilization": 0.551, "design__instance__count__class:sequential_cell": 8,
    "timing__setup__ws": 3.59, "timing__hold__ws": 0.132, "timing__setup__tns": 0, "timing__hold__tns": 0,
    "timing__setup_vio__count": 0, "timing__hold_vio__count": 0,
    "timing__setup__ws__corner:nom_tt_025C_1v80": 5.7, "timing__hold__ws__corner:nom_tt_025C_1v80": 0.375,
    "timing__setup__ws__corner:max_ss_100C_1v60": 3.59, "timing__hold__ws__corner:max_ss_100C_1v60": 1.07,
    "magic__drc_error__count": 0, "design__lvs_error__count": 0, "antenna__violating__nets": 2,
}

CONSOLE = """\
[22:29:12] ERROR    1 Lint errors found.                          checker.py:127
[22:33:07] ERROR    The following error was encountered while    __main__.py:189
                    running the flow:
                    One or more deferred errors were
                    encountered:
                    Setup violations found in the following
                    corners:
                    * max_tt_025C_1v80
[22:33:07] ERROR    LibreLane will now quit.                     __main__.py:190
"""
VERILATOR = ("%Error: /w/c/src/top.v:9:31: syntax error, unexpected ';', expecting IDENTIFIER-for-type\n"
             "%Warning-UNUSEDSIGNAL: /w/c/src/top.v:3:5: Signal is not used: 'x'\n")


def test_messages_come_with_file_and_line_and_timing_violations_are_not_errors():
    m = asic.parse_messages(VERILATOR + CONSOLE, root=Path("/w/c"))
    assert m["errors"][0] == {"id": None, "message": "syntax error, unexpected ';', expecting IDENTIFIER-for-type", "file": "src/top.v", "line": 9}
    assert m["warnings"][0]["id"] == "UNUSEDSIGNAL" and m["warnings"][0]["line"] == 3
    assert [e["message"] for e in m["errors"][1:]] == ["1 Lint errors found."]        # no "will now quit", no setup violations
    assert asic.timing_failed_only(CONSOLE) and not asic.timing_failed_only("[00:00:00] ERROR    1 Lint errors found.   x.py:1\n")


def test_timing_has_the_vivado_meaning_and_unconstrained_is_not_met():
    t = asic.parse_timing(METRICS, 10.0)
    assert (t["wns_ns"], t["whs_ns"], t["timing_met"], t["clock_period_ns"]) == (3.59, 0.132, True, 10.0)
    assert {c["corner"]: c["hold_ws_ns"] for c in t["corners"]} == {"nom_tt_025C_1v80": 0.375, "max_ss_100C_1v60": 1.07}
    assert asic.parse_timing({**METRICS, "timing__setup_vio__count": 3}, None)["timing_met"] is False
    assert asic.parse_timing({**METRICS, "timing__hold_vio__count": 1}, None)["timing_met"] is False
    none = asic.parse_timing({**METRICS, "timing__setup__ws": 1.0000000433e42}, None)      # OpenSTA: "No paths found"
    assert none["timing_met"] is None and "CLOCK_PORT" in none["warning"]
    assert asic.parse_timing({}, None) is None


def test_area_signoff_power_and_report_parsers():
    a = asic.parse_area(METRICS)
    assert a["cells"] == 71 and a["cell_area_um2"] == 690.662 and a["utilization_pct"] == 55.1 and a["die_area_um2"] == 2657.62
    s = asic.parse_signoff(METRICS, asic.parse_manufacturability("* Antenna\nPassed ✅\n\n* LVS\nPassed ✅\n\n* DRC\nFailed ❌\n"))
    assert s["antenna_violating_nets"] == 2 and s["magic_drc_errors"] == 0
    assert s["manufacturability"] == {"antenna": "Passed", "lvs": "Passed", "drc": "Failed"}
    rpt = ("Group  Internal  Switching  Leakage  Total\n------\nSequential  4.0e-04 5.3e-05 7.1e-10 4.6e-04  36.2%\n"
           "Total                9.208748e-04 3.541709e-04 4.004236e-09 1.275050e-03 100.0%\n   72.2%  27.8%  0.0%\n")
    assert asic.parse_power_rpt(rpt) == {"internal_w": 9.208748e-04, "switching_w": 3.541709e-04, "leakage_w": 4.004236e-09, "total_w": 1.27505e-03}
    paths = asic.parse_paths("Startpoint: en (input port clocked by clk)\nEndpoint: _53_ (rising edge-triggered flip-flop clocked by clk)\n"
                             "Path Group: clk\nPath Type: max\n  3.593802   slack (MET)\n")
    assert paths == [{"startpoint": "en (input port clocked by clk)", "endpoint": "_53_ (rising edge-triggered flip-flop clocked by clk)",
                      "path_group": "clk", "slack_ns": 3.593802, "met": True}]
    stat = "      222  3294.41 cells\n       64 1.68E+03   sky130_fd_sc_hd__dfrtp_2\n       31  193.936   sky130_fd_sc_hd__nand2_2\n"
    assert asic.parse_stat(stat) == {"sky130_fd_sc_hd__dfrtp_2": 64, "sky130_fd_sc_hd__nand2_2": 31}


def test_a_flow_that_stopped_early_reports_no_timing_verdict(env):
    assert tools.project_init("a", toolchain="asic", template="counter")["ok"]
    p = config.Project.load("a")
    for name in ("06-yosys-synthesis", "08-checker-yosyssynthchecks"):     # a run that died after synthesis
        (asic.run_dir(p) / name).mkdir(parents=True)
    (asic.run_dir(p) / "06-yosys-synthesis" / "state_out.json").write_text(json.dumps({"metrics": METRICS}))
    assert asic.read_metrics(p) == METRICS
    assert asic.stages_completed(p) == []                                  # rtl needs the lint checker's state
    assert list(asic.results(p)) == ["area"]                               # METRICS has timing, but it is no verdict before impl


def test_config_and_overrides(env):
    assert tools.project_init("a", toolchain="asic", template="counter")["ok"]
    cfg = tools.get_config("a")
    assert cfg["config"]["part"] == "sky130A" and cfg["config"]["clock_mhz"] == 100 and cfg["config"]["asic"] == {"FP_CORE_UTIL": 30}
    assert not any("constraints" in w for w in cfg["warnings"])            # no .sdc needed
    p = config.Project.load("a")
    j = asic.config_json(p, p.design_files(), [])
    assert j["CLOCK_PERIOD"] == 10.0 and j["CLOCK_PORT"] == "clk" and j["DESIGN_NAME"] == "top" and j["FP_CORE_UTIL"] == 30
    assert tools.set_config("a", {"asic": {"SYNTH_STRATEGY": "AREA 0"}})["ok"] is False        # a space
    assert tools.set_config("a", {"asic": {"CLOCK_PORT": "clock", "SYNTH_STRATEGY": "AREA_0"}})["ok"]
    assert asic.config_json(config.Project.load("a"), p.design_files(), [])["CLOCK_PORT"] == "clock"
    for bad in ({"DESIGN_NAME": "x"}, {"VERILOG_FILES": []}, {"fp_core_util": 3}, {"PDN": "dir::../x"}, {"X": "/etc/passwd"},
                {"X": {"a": 1}}, {"X": float("nan")}, ["x"]):
        assert tools.set_config("a", {"asic": bad})["ok"] is False, bad
    assert tools.set_config("a", {"part": "sky130B"})["ok"] is False and tools.set_config("a", {"part": "xc7a35ticsg324-1L"})["ok"] is False
    assert tools.set_config("a", {"sim_unisim": True})["ok"] is False
    assert tools.program_device("a", confirm=True)["ok"] is False and tools.run_tcl("a", "puts hi")["ok"] is False
    assert tools.list_parts(toolchain="asic")["examples"] == ["sky130A", "gf180mcuD"]
    assert tools.set_config("a", {"part": "gf180mcuD"})["ok"]
    assert tools.set_config("a", {"macros": {RAM: {"instances": {"u": {}}}}})["ok"] is False        # SRAM macros: sky130A only
    tools.set_config("a", {"out_of_context": True})
    assert "out_of_context" in tools.build("a", until="synth")["error"]


def finished(r):
    """A tool call that outlasts wait_seconds returns status 'running' (a slow CI runner does): poll it to the end."""
    while r.get("status") == "running":
        r = tools.job_status(r["job_id"], wait_seconds=60)
    return r


@needs_librelane
def test_real_flow_counter(env):
    assert tools.environment_info(toolchain="asic")["tools_found"]
    assert tools.project_init("c", toolchain="asic", template="counter")["ok"]
    assert finished(tools.check_syntax("c"))["ok"]
    sim = finished(tools.simulate("c"))
    assert sim["ok"] and sim["verdict"] == "pass"

    b = finished(tools.build("c", until="bitstream"))
    assert b["ok"], b
    assert b["stages_completed"] == ["rtl", "synth", "impl", "bitstream"]
    r = b["results"]
    assert r["timing"]["timing_met"] is True and 0 < r["timing"]["wns_ns"] < 10 and r["timing"]["clock_period_ns"] == 10.0   # a real clock, not "No paths found"
    assert r["signoff"]["manufacturability"] == {"antenna": "Passed", "lvs": "Passed", "drc": "Passed"}
    assert r["area"]["sequential_cells"] == 8 and 0 < r["power"]["total_w"] < 1e-3
    assert any(a.endswith("/gds/top.gds") for a in b["artifacts"])
    assert tools.get_report("c", kind="timing_paths")["parsed"]["paths"][0]["met"] is True
    assert tools.get_report("c", kind="lvs")["ok"]

    # a clock far beyond the process: the flow finishes, timing is flagged and the build is still ok
    tools.set_config("c", {"clock_mhz": 1000})
    f = finished(tools.build("c", until="bitstream"))
    assert f["ok"] and f["results"]["timing"]["timing_met"] is False and f["results"]["timing"]["wns_ns"] < 0 and "NOT met" in f["hint"]

    # a die too dense to place: the error says what to change
    tools.set_config("c", {"clock_mhz": 100, "asic": None})
    d = finished(tools.build("c", until="bitstream"))
    assert d["ok"] is False and "FP_CORE_UTIL" in d["hint"] and d["stages_completed"] == ["rtl", "synth"] and "timing" not in d["results"]
    tools.set_config("c", {"asic": {"FP_CORE_UTIL": 30}})

    # errors come back with file and line
    tools.write_file("c", "src/top.v", "module top(input clk, output q);\n  assign q = ;\nendmodule\n")
    for res in (finished(tools.check_syntax("c")), finished(tools.build("c", until="rtl"))):
        assert res["ok"] is False
        assert any(e.get("file") == "src/top.v" and e.get("line") == 2 for e in res["messages"]["errors"]), res["messages"]


# ------------------------------------------------------------------ SRAM macros
RAM = "sky130_sram_1kbyte_1rw1r_32x256_8"
SRAM_TOP = """module top (input clk, input rst, input we, input [7:0] addr, input [31:0] din, output reg [31:0] dout);
    wire [31:0] q0;
    sky130_sram_1kbyte_1rw1r_32x256_8 u_ram (
        .clk0(clk), .csb0(1'b0), .web0(~we), .wmask0(4'hf), .addr0(addr), .din0(din), .dout0(q0),
        .clk1(clk), .csb1(1'b1), .addr1(8'd0), .dout1());
    always @(posedge clk) dout <= q0;
endmodule
"""
SRAM_TB = """`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, we = 0; reg [7:0] addr = 0; reg [31:0] din = 0; wire [31:0] dout;
  top dut (.clk(clk), .rst(rst), .we(we), .addr(addr), .din(din), .dout(dout));
  always #5 clk = ~clk;
  initial begin
    repeat (3) @(posedge clk); rst <= 0;
    @(negedge clk); we <= 1; addr <= 8'd5; din <= 32'hdeadbeef;
    @(negedge clk); we <= 0;
    repeat (4) @(negedge clk);
    if (dout === 32'hdeadbeef) $display("PASS: read back %h", dout); else $display("FAIL: got %h", dout);
    $finish;
  end
endmodule
"""


@pytest.fixture
def fake_pdk(tmp_path, monkeypatch):
    """A PDK directory with just the SRAM macro LEF the layout code reads (479.78 x 397.5 um)."""
    m = tmp_path / "pdk" / "sky130A"
    (m / "libs.tech").mkdir(parents=True)
    for sub, ext in (("lef", "lef"), ("lib", None), ("gds", "gds"), ("verilog", "v"), ("spice", "spice")):
        (m / "libs.ref" / "sky130_sram_macros" / sub).mkdir(parents=True)
    d = m / "libs.ref" / "sky130_sram_macros"
    (d / "lef" / f"{RAM}.lef").write_text(f"MACRO {RAM}\n   CLASS BLOCK ;\n   SIZE 479.78 BY 397.5 ;\nEND {RAM}\n")
    (d / "lib" / f"{RAM}_TT_1p8V_25C.lib").write_text("pin(a){\n  max_transition       : 0.04;\n}\npin(b){ max_transition : 0.3 ; }\n")
    monkeypatch.setenv("PDK_ROOT", str(tmp_path / "pdk"))
    return d


def test_macro_rules(env):
    assert tools.project_init("a", toolchain="asic", template="counter")["ok"]
    ok = {RAM: {"instances": {"u_ram": {"location": [100, 200], "orientation": "FN"}, "core.ram1": {}}}}
    assert tools.set_config("a", {"macros": ok})["ok"]
    for bad in ({"sky130_sram_9kbyte": {"instances": {"u": {}}}}, {RAM: {"instances": {}}}, {RAM: {}}, {RAM: {"instances": {"u r": {}}}},
                {RAM: {"instances": {"u": {"location": [1]}}}}, {RAM: {"instances": {"u": {"location": [-5, 0]}}}},
                {RAM: {"instances": {"u": {"orientation": "E"}}}}, {RAM: {"instances": {"u": {"gds": "x.gds"}}}},
                {RAM: {"instances": {"u": {}}, "gds": "/etc/passwd"}}, [RAM]):
        assert tools.set_config("a", {"macros": bad})["ok"] is False, bad
    assert tools.set_config("a", {"asic": {"MACROS": 1}})["ok"] is False                   # reserved: macros has its own key
    tools.project_init("v", template="counter")
    assert "macros are for the asic toolchain" in tools.set_config("v", {"macros": ok})["error"]


def test_macro_layout_and_config(env, fake_pdk, monkeypatch):
    monkeypatch.setattr(asic, "_prefix", lambda: [])                                        # no LibreLane needed to build the command line
    tools.project_init("a", toolchain="asic", template="counter")
    two = {RAM: {"instances": {"u0": {}, "u1": {"orientation": "FS"}}}}
    tools.set_config("a", {"macros": two})
    p = config.Project.load("a")
    rects, die = asic.macro_layout(p)
    assert [(r[1], r[2], r[3]) for r in rects] == [("u0", 60, 60), ("u1", 60 + 479.78 + 60, 60)]          # a row along the bottom
    assert die == (60 + 479.78 + 60 + 479.78 + 60, 60 + 397.5 + 60 + 250)                                  # (1139.56, 767.5)
    c = asic.config_json(p, p.design_files(), [], p.build / "librelane")
    assert c["DIE_AREA"] == [0, 0, 1139.56, 767.5] and c["FP_SIZING"] == "absolute"
    assert c["PDN_MACRO_CONNECTIONS"] == ["u0 VPWR VGND vccd1 vssd1", "u1 VPWR VGND vccd1 vssd1"]
    m = c["MACROS"][RAM]
    assert m["instances"] == {"u0": {"location": [60.0, 60.0], "orientation": "N"}, "u1": {"location": [599.78, 60.0], "orientation": "FS"}}
    assert m["lef"][0].endswith(f"lef/{RAM}.lef") and m["vh"][0].endswith(f"verilog/{RAM}.v")
    assert c["RUN_MAGIC_DRC"] is False and c["RUN_LVS"] is False
    patched = (p.build / "librelane" / "macros" / f"{RAM}.lib").read_text()
    assert patched.count("0.5") == 1 and "0.04" not in patched and "0.3 ;" in patched                      # only the 0.04 limit is relaxed
    # an explicit location sizes the die from it; asic overrides win
    tools.set_config("a", {"macros": {RAM: {"instances": {"u": {"location": [100, 200]}}}}, "asic": {"DIE_AREA": [0, 0, 1000, 1000]}})
    p = config.Project.load("a")
    assert asic.macro_layout(p)[1] == (100 + 479.78 + 60, 200 + 397.5 + 60 + 250)
    assert asic.config_json(p, p.design_files(), [])["DIE_AREA"] == [0, 0, 1000, 1000]
    assert " ".join(asic.build_steps(p, p.design_files(), "bitstream", [])[0].argv).endswith("--to KLayout.Render")   # no Magic / DRC / LVS
    assert "--to Checker.LintErrors" in " ".join(asic.build_steps(p, p.design_files(), "rtl", [])[0].argv)


def test_model_fix_and_slew_relaxation():
    model = "module m;\n  // All inputs are registers\n  always @(posedge c) $display(mem[a]);\nreg [DATA_WIDTH-1:0]    mem [0:RAM_DEPTH-1];\n  always @(negedge c) x = 1;\nendmodule\n"
    fixed = asic.fix_model_order(model)
    assert fixed.index("mem [0:RAM_DEPTH-1]") < fixed.index("$display") and fixed.count("mem [0:RAM_DEPTH-1]") == 1
    assert asic.fix_model_order(fixed) == fixed                                                           # already in order
    assert asic.relax_macro_lib("max_transition       : 0.04;\nmax_transition : 0.04 ;\nmax_transition: 0.4;") == \
        "max_transition       : 0.5;\nmax_transition : 0.5 ;\nmax_transition: 0.4;"


@needs_librelane
def test_real_flow_with_an_sram_macro(env):
    assert tools.project_init("r", toolchain="asic", template="counter")["ok"]
    tools.write_file("r", "src/top.v", SRAM_TOP)
    tools.write_file("r", "tb/tb.v", SRAM_TB)
    assert tools.set_config("r", {"asic": None, "macros": {RAM: {"instances": {"u_ram": {}}}}})["ok"]
    assert tools.list_parts(toolchain="asic")["sram_macros"][RAM]["bytes"] == 1024
    assert finished(tools.check_syntax("r"))["ok"]
    sim = finished(tools.simulate("r"))
    assert sim["ok"] and sim["verdict"] == "pass"                                                         # the model reads back what was written

    b = finished(tools.build("r", until="bitstream"))
    assert b["ok"], b
    assert b["stages_completed"] == ["rtl", "synth", "impl", "bitstream"]
    r = b["results"]
    assert r["area"]["macros"] == 1 and 150_000 < r["area"]["macro_area_um2"] < 250_000                   # 479.78 x 397.5 um
    assert r["timing"]["timing_met"] is True and r["timing"]["wns_ns"] > 0
    assert r["signoff"]["route_drc_errors"] == 0 and "not_run" in r["signoff"] and "manufacturability" not in r["signoff"]
    assert r["macros"]["instances"][0]["instance"] == "u_ram"
    assert any(a.endswith("klayout_gds/top.klayout.gds") for a in b["artifacts"]) and any(a.endswith("render/top.png") for a in b["artifacts"])
    assert tools.get_report("r", kind="drc")["ok"] is False and tools.get_report("r", kind="antenna")["ok"]
    for level in ("functional", "timing"):                                                                 # the routed netlist keeps the data too
        g = finished(tools.simulate("r", gate_level=level))
        assert g["ok"] and g["verdict"] == "pass", (level, g["output_tail"])


# ------------------------------------------------------------------ gate-level simulation
SDF = """(DELAYFILE
 (SDFVERSION "3.0")
 (VOLTAGE 1.800::1.800)
 (TEMPERATURE 25.000::25.000)
 (CELL
  (CELLTYPE "top")
  (INSTANCE )
  (DELAY
   (ABSOLUTE
    (INTERCONNECT clk _1_.CLK (0.378:0.378:0.378) (0.199:0.199:0.199))
    (INTERCONNECT input1.X u_ram.addr0[0] (0.001:0.001:0.001) (0.001:0.001:0.001))
    (INTERCONNECT u_ram.dout0[3] _2_.A (0.002:0.002:0.002) (0.002:0.002:0.002))
   )
  )
 )
 (CELL
  (CELLTYPE "sky130_fd_sc_hd__dfrtp_2")
  (INSTANCE _1_)
  (DELAY
   (ABSOLUTE
    (IOPATH (posedge CLK) Q (0.4:0.4:0.4) (0.4:0.4:0.4))
   )
  )
  (TIMINGCHECK
   (SETUP D (posedge CLK) (0.1:0.1:0.1))
   (HOLD D (posedge CLK) (-0.05:-0.05:-0.05))
  )
 )
 (CELL
  (CELLTYPE "sky130_sram_1kbyte_1rw1r_32x256_8")
  (INSTANCE u_ram)
  (DELAY
   (ABSOLUTE
    (IOPATH clk0 dout0[0] (0.371:0.371:0.371) (0.371:0.371:0.371))
   )
  )
 )
)
"""


def test_sdf_is_reduced_to_what_icarus_takes():
    out = asic.simplify_sdf(SDF, {RAM: ("u_ram",)})
    assert "VOLTAGE" not in out and "TEMPERATURE" not in out and "TIMINGCHECK" not in out and "SETUP" not in out
    assert "sky130_sram" not in out and "u_ram" not in out                                   # the macro's cell and nets are gone
    assert "(INTERCONNECT clk _1_.CLK (0.378:0.378:0.378)" in out and "(IOPATH (posedge CLK) Q (0.4:0.4:0.4)" in out
    assert out.count("(") == out.count(")")                                                  # still balanced
    assert "TIMINGCHECK" not in asic.simplify_sdf(SDF) and "u_ram" in asic.simplify_sdf(SDF)  # macros only removed when given


def test_dut_path_comes_from_the_testbench(env):
    tools.project_init("a", toolchain="asic", template="counter")
    p = config.Project.load("a")
    tb = env / "a" / "tb" / "x.v"
    tb.write_text("module tb;\n  // top fake (.a(b));\n  top #(.WIDTH(8)) \n   u_dut (.clk(clk));\nendmodule\n")
    assert asic.find_dut(p, "tb", [tb]) == "tb.u_dut"
    tb.write_text("module tb; other o(); endmodule\n")
    with pytest.raises(tools.ToolError, match="dut_path"):
        asic.find_dut(p, "tb", [tb])
    assert "build(until='impl')" in tools.simulate("a", gate_level="timing")["error"]       # nothing built yet
    assert tools.simulate("a", gate_level="rtl")["ok"] is False


TIMING_TB = """`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, en = 0; wire [7:0] count; reg [7:0] prev;
  top dut (.clk(clk), .rst(rst), .en(en), .count(count));
  always #5 clk = ~clk;
  initial begin
    repeat (3) @(posedge clk); rst <= 0; en <= 1;
    @(negedge clk); prev = count;
    @(posedge clk); #0.05;                           // 50 ps after the edge: faster than any flip-flop's clock-to-Q
    if (count === prev) $display("LATE: the output had not changed yet"); else $display("EARLY: the output changed at once");
    $finish;
  end
endmodule
"""


@needs_librelane
def test_real_gate_level_simulation_applies_the_sdf_delays(env):
    assert tools.project_init("g", toolchain="asic", template="counter")["ok"]
    tools.write_file("g", "tb/tb.v", TIMING_TB)
    assert finished(tools.build("g", until="impl"))["ok"]
    rtl = finished(tools.simulate("g", pass_regex="EARLY", fail_regex="LATE"))
    assert rtl["ok"] and rtl["verdict"] == "pass"                                      # RTL and zero-delay gates: no delay at all
    fn = finished(tools.simulate("g", gate_level="functional", pass_regex="EARLY", fail_regex="LATE"))
    assert fn["ok"] and fn["verdict"] == "pass", fn["output_tail"]
    t = finished(tools.simulate("g", gate_level="timing", pass_regex="LATE", fail_regex="EARLY|SDF ERROR"))
    assert t["ok"] and t["verdict"] == "pass", t["output_tail"]                          # the SDF's clock-to-Q (about 0.3 ns) is applied
    for bad in ("nom_tt_025C_1v81", "tt"):
        assert "available" in finished(tools.simulate("g", gate_level="timing", sdf_corner=bad))["error"] or "sdf_corner" in \
            finished(tools.simulate("g", gate_level="timing", sdf_corner=bad))["error"]
    ss = finished(tools.simulate("g", gate_level="timing", sdf_corner="max_ss_100C_1v60", pass_regex="LATE", fail_regex="EARLY|SDF ERROR"))
    assert ss["ok"], ss["output_tail"]


# ------------------------------------------------------------------ gf180mcuD
def test_gf180_defaults(env, monkeypatch):
    monkeypatch.setattr(asic, "_prefix", lambda: [])
    assert tools.project_init("g", part="gf180mcuD", toolchain="asic", template="counter")["ok"]
    cfg = tools.get_config("g")["config"]
    assert cfg["part"] == "gf180mcuD" and cfg["clock_mhz"] == 50                                  # 5 V cells are slower
    assert tools.project_init("s", part="sky130B", toolchain="asic", template="counter")["ok"] is False
    assert asic.PDKS["gf180mcuD"].corner == "nom_tt_025C_5v00" and asic.PDKS["sky130A"].corner == "nom_tt_025C_1v80"
    p = config.Project.load("g")
    assert " ".join(asic.build_steps(p, p.design_files(), "rtl", [])[0].argv).count("gf180mcuD") == 1
    assert asic.config_json(p, p.design_files(), [])["CLOCK_PERIOD"] == 20.0


@needs_librelane
def test_real_gf180_flow_and_gate_level(env):
    assert tools.project_init("g", part="gf180mcuD", toolchain="asic", template="counter")["ok"]
    assert finished(tools.simulate("g"))["verdict"] == "pass"
    b = finished(tools.build("g", until="bitstream"))
    assert b["ok"], b
    r = b["results"]
    assert r["timing"]["timing_met"] is True and r["timing"]["clock_period_ns"] == 20.0
    assert {c["corner"] for c in r["timing"]["corners"]} >= {"nom_tt_025C_5v00", "max_ss_125C_4v50", "min_ff_n40C_5v50"}
    assert r["power"]["corner"] == "nom_tt_025C_5v00" and 0 < r["power"]["total_w"] < 1e-2
    assert r["signoff"]["manufacturability"]["drc"] == "Passed" and "KLayout DRC" in r["signoff"]["not_run"]
    assert r["area"]["sequential_cells"] == 8
    for level in ("functional", "timing"):
        g = finished(tools.simulate("g", gate_level=level))
        assert g["ok"] and g["verdict"] == "pass", (level, g["output_tail"])
    tools.write_file("g", "tb/tb.v", TIMING_TB)                                                  # delays really applied, as for sky130
    assert finished(tools.simulate("g", gate_level="functional", pass_regex="EARLY", fail_regex="LATE"))["ok"]
    t = finished(tools.simulate("g", gate_level="timing", pass_regex="LATE", fail_regex="EARLY|SDF ERROR"))
    assert t["ok"] and t["verdict"] == "pass", t["output_tail"]
