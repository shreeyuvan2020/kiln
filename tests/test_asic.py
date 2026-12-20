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

POWER_RPT = ("Group  Internal  Switching  Leakage  Total\n------\n"
             "Total                9.208748e-04 3.541709e-04 4.004236e-09 1.275050e-03 100.0%\n   72.2%  27.8%  0.0%\n")


def test_results_tool_reads_a_finished_build(env):
    """The results tool answers from disk, so a finished build can be read after the job's reply is gone."""
    assert tools.project_init("a", toolchain="asic", template="counter")["ok"]
    p = config.Project.load("a")
    _fake_run(p, asic.run_dir(p), METRICS, ("rtl", "synth", "cts", "impl", "bitstream"),
              {"55-openroad-stapostpnr/nom_tt_025C_1v80/power.rpt": POWER_RPT})
    r = tools.results("a")
    assert r["ok"] and r["stages_completed"] == ["rtl", "synth", "cts", "impl", "bitstream"]
    assert r["timing"]["stage"] == "route" and r["timing"]["wns_ns"] == 3.59
    assert r["power"]["corner"] == "nom_tt_025C_1v80" and r["power"]["total_w"] == 1.27505e-03
    assert r["power"]["corners"]["nom_tt_025C_1v80"]["internal_w"] == 9.208748e-04   # every corner, not just the total
    assert r["area"]["die_area_um2"] == 2657.62


def test_results_tool_reports_a_cts_stop_and_refuses_an_empty_build(env):
    assert tools.project_init("a", toolchain="asic", template="counter")["ok"]
    p = config.Project.load("a")
    _fake_run(p, asic.run_dir(p), METRICS, ("rtl", "synth", "cts"))
    r = tools.results("a")
    assert r["stages_completed"] == ["rtl", "synth", "cts"] and r["timing"]["stage"] == "cts"
    # the same run with a later step that finished is a failure past CTS, not a cts stop
    (asic.run_dir(p) / "37-openroad-resizertimingpostcts").mkdir()
    (asic.run_dir(p) / "37-openroad-resizertimingpostcts" / "state_out.json").write_text("{}")
    assert "timing" not in tools.results("a")
    shutil.rmtree(p.build)
    assert tools.results("a")["ok"] is False and "run build first" in tools.results("a")["error"]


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
                {"X": float("nan")}, ["x"]):
        assert tools.set_config("a", {"asic": bad})["ok"] is False, bad
    # a glob is a word: EXTRA_EXCLUDED_CELLS takes `sky130_fd_sc_hd__clkdlybuf*`, and eight hand-written
    # names for one family is how a typo gets in
    assert tools.set_config("a", {"asic": {"EXTRA_EXCLUDED_CELLS": ["sky130_fd_sc_hd__clkdlybuf*",
                                                                    "sky130_fd_sc_hd__buf_1"]}})["ok"]
    # dict-valued variables exist (KLAYOUT_DRC_DEFINES), so an object is allowed — but not one that smuggles a path
    assert tools.set_config("a", {"asic": {"KLAYOUT_DRC_DEFINES": {"feol": "1", "beol": "1"}}})["ok"]
    assert asic.config_json(config.Project.load("a"), p.design_files(), [])["KLAYOUT_DRC_DEFINES"] == {"feol": "1", "beol": "1"}
    assert tools.set_config("a", {"asic": {"KLAYOUT_DRC_DEFINES": {"x": "dir::../y"}}})["ok"] is False
    assert asic.config_json(config.Project.load("a"), p.design_files(), [])["EXTRA_EXCLUDED_CELLS"][0] == \
        "sky130_fd_sc_hd__clkdlybuf*"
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
    assert b["stages_completed"] == ["rtl", "synth", "cts", "impl", "bitstream"]   # a full flow passes through cts
    r = b["results"]
    assert r["timing"]["timing_met"] is True and 0 < r["timing"]["wns_ns"] < 10 and r["timing"]["clock_period_ns"] == 10.0   # a real clock, not "No paths found"
    assert r["signoff"]["manufacturability"] == {"antenna": "Passed", "lvs": "Passed", "drc": "Passed"}
    assert r["area"]["sequential_cells"] == 8 and 0 < r["power"]["total_w"] < 1e-3
    assert any(a.endswith("/gds/top.gds") for a in b["artifacts"])
    assert tools.get_report("c", kind="timing_paths")["parsed"]["paths"][0]["met"] is True
    assert tools.get_report("c", kind="lvs")["ok"]
    v = tools.get_report("c", kind="violations")["parsed"]
    assert v["clean"] is True and {"drc", "lvs", "antenna"} <= set(v["checked"])                 # real reports of a clean run parse as clean
    w = tools.shuttle_check("c", shuttle="chipignite/user_project_wrapper")                       # sky130A, but not Caravel's die or top
    st = {c["check"]: c["status"] for c in w["checks"]}
    assert not w["ready"] and st["pdk"] == "pass" and st["die_size"] == "fail" and st["top_module"] == "fail" and st["signoff"] == "pass"

    # a clock far beyond the process: the flow finishes, timing is flagged and the build is still ok
    tools.set_config("c", {"clock_mhz": 1000})
    f = finished(tools.build("c", until="bitstream"))
    assert f["ok"] and f["results"]["timing"]["timing_met"] is False and f["results"]["timing"]["wns_ns"] < 0 and "NOT met" in f["hint"]

    # a die too dense to place: the error says what to change
    tools.set_config("c", {"clock_mhz": 100, "asic": None})
    d = finished(tools.build("c", until="bitstream"))
    assert d["ok"] is False and "FP_CORE_UTIL" in d["hint"] and d["stages_completed"] == ["rtl", "synth", "cts"]   # it fails in the resizer, past CTS
    assert "timing" not in d["results"]                       # post-CTS timing is only a result when cts was asked for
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


@needs_librelane
def test_build_resume_keeps_the_run_and_omits_overwrite(env):
    """A killed sky130A flow continues from its last completed step instead of restarting from RTL."""
    tools.project_init("r", toolchain="asic", part="sky130A", top="top")
    p = config.Project.load("r")
    (p.root / "src" / "top.v").write_text("module top(input clk, output q); reg r; always @(posedge clk) r <= ~r; assign q = r; endmodule\n")
    p.build.joinpath("librelane", "runs", "run", "final").mkdir(parents=True)
    marker = p.build / "librelane" / "runs" / "run" / "final" / "keep.txt"
    marker.write_text("state LibreLane will reload\n")

    steps = asic.build_steps(p, p.design_files(), "bitstream", [], resume=True)
    argv = " ".join(steps[0].argv)
    assert "--overwrite" not in argv
    assert steps[0].cwd == p.build / "librelane"
    assert marker.is_file()                                    # the run dir survived the step being built

    fresh = " ".join(asic.build_steps(p, p.design_files(), "bitstream", [])[0].argv)
    assert "--overwrite" in fresh
    assert not marker.exists()                                 # a fresh build does clear it


def test_resume_point_names_the_step_that_did_not_finish(env):
    """Without --from LibreLane re-executes every step, so the id has to come from the flow log."""
    work = env / "build" / "librelane"
    run = work / "runs" / "run"
    run.mkdir(parents=True)
    (run / "flow.log").write_text(
        "Running 'Yosys.Synthesis' at 'runs/run/06-yosys-synthesis'…\n"
        "Running 'OpenROAD.DiodesOnPorts' at 'runs/run/41-odb-diodesonports'…\n"
        "Running 'OpenROAD.RepairAntennas' at 'runs/run/42-openroad-repairantennas'…\n"
        "Running 'OpenROAD.DiodeInsertion' at 'runs/run/42-openroad-repairantennas/1-openroad-diodeinsertion'…\n")
    for done in ("06-yosys-synthesis", "41-odb-diodesonports"):
        (run / done).mkdir()
        (run / done / "state_out.json").write_text("{}")
    # a composite step: substep directories, no state_out.json of its own
    (run / "42-openroad-repairantennas" / "1-openroad-diodeinsertion").mkdir(parents=True)

    # the substep id is not in the flow's step list, so the parent is the legal --from target
    assert asic.resume_point(work) == "OpenROAD.RepairAntennas"

    # every started step finished: the last top-level one is re-run rather than guessing the next id
    (run / "42-openroad-repairantennas" / "state_out.json").write_text("{}")
    assert asic.resume_point(work) == "OpenROAD.RepairAntennas"

    # a line whose directory was removed by hand is not an unfinished step
    (run / "42-openroad-repairantennas" / "state_out.json").unlink()
    shutil.rmtree(run / "42-openroad-repairantennas")
    assert asic.resume_point(work) == "OpenROAD.DiodesOnPorts"   # finished, so it is the fallback

    assert asic.resume_point(env / "nowhere") is None             # no log, nothing to resume from


def test_stale_steps_are_what_a_from_step_rerun_replaces(env):
    """A re-run numbers its steps after the old ones, so the old tail is stale and must go."""
    work = env / "build" / "librelane"
    run = work / "runs" / "run"
    run.mkdir(parents=True)
    (run / "flow.log").write_text(
        "Running 'OpenROAD.STAMidPNR-3' at 'runs/run/47-openroad-stamidpnr-3'…\n"
        "Running 'OpenROAD.DetailedRouting' at 'runs/run/48-openroad-detailedrouting'…\n"
        "Running 'OpenROAD.STAPostPNR' at 'runs/run/55-openroad-stapostpnr'…\n")
    for d in ("47-openroad-stamidpnr-3", "48-openroad-detailedrouting", "55-openroad-stapostpnr", "final"):
        (run / d).mkdir()

    stale = [d.name for d in asic.stale_steps(work, "OpenROAD.DetailedRouting")]
    assert stale == ["55-openroad-stapostpnr", "final"]          # DRT's own dir is kept: it holds state_in.json
    assert asic.stale_steps(work, "OpenROAD.NeverRan") == []


def test_a_step_rerun_twice_hands_over_the_newest_state(env):
    """A restart from an earlier step re-runs X on a new state; a later from_step X must use that one."""
    work = env / "build" / "librelane"
    run = work / "runs" / "run"
    run.mkdir(parents=True)
    (run / "flow.log").write_text(
        "Running 'OpenROAD.DetailedRouting' at 'runs/run/48-openroad-detailedrouting'…\n"
        "Running 'OpenROAD.STAPostPNR' at 'runs/run/55-openroad-stapostpnr'…\n"
        "Running 'OpenROAD.DetailedRouting' at 'runs/run/70-openroad-detailedrouting'…\n"
        "Running 'OpenROAD.STAPostPNR' at 'runs/run/77-openroad-stapostpnr'…\n")
    for d in ("48-openroad-detailedrouting", "55-openroad-stapostpnr", "70-openroad-detailedrouting",
              "77-openroad-stapostpnr", "final"):
        (run / d).mkdir()
    (run / "48-openroad-detailedrouting" / "state_in.json").write_text('{"before": "old"}')
    (run / "70-openroad-detailedrouting" / "state_in.json").write_text('{"before": "new"}')

    # the newest run of DRT, not the first: the older one predates the restart that changed its input
    assert asic.step_state_before(work, "OpenROAD.DetailedRouting") == run / "70-openroad-detailedrouting" / "state_in.json"
    stale = [d.name for d in asic.stale_steps(work, "OpenROAD.DetailedRouting")]
    assert stale == ["77-openroad-stapostpnr", "final"]      # the newest DRT run and everything before it stay


@needs_librelane
def test_build_from_step_reruns_one_step_of_a_finished_run(env):
    """Re-running DRT with a changed setting must cost one step, and must load DRT's own state."""
    tools.project_init("s", toolchain="asic", part="sky130A", top="top")
    p = config.Project.load("s")
    (p.root / "src" / "top.v").write_text("module top(input clk, output q); reg r; always @(posedge clk) r <= ~r; assign q = r; endmodule\n")
    run = p.build / "librelane" / "runs" / "run"
    run.mkdir(parents=True)
    (run / "flow.log").write_text(
        "Running 'OpenROAD.STAMidPNR-3' at 'runs/run/47-openroad-stamidpnr-3'…\n"
        "Running 'OpenROAD.DetailedRouting' at 'runs/run/48-openroad-detailedrouting'…\n"
        "Running 'Misc.ReportManufacturability' at 'runs/run/81-misc-reportmanufacturability'…\n")
    for d in ("47-openroad-stamidpnr-3", "48-openroad-detailedrouting", "81-misc-reportmanufacturability"):
        (run / d).mkdir()
        (run / d / "state_out.json").write_text('{"step": "%s"}' % d)
    (run / "48-openroad-detailedrouting" / "state_in.json").write_text('{"before": "detailed routing"}')

    steps = asic.build_steps(p, p.design_files(), "bitstream", [], from_step="OpenROAD.DetailedRouting")
    argv = " ".join(steps[0].argv)
    assert "--from OpenROAD.DetailedRouting" in argv
    assert "--overwrite" not in argv
    # the state before DRT, not the newest one: on a finished run the newest is the final state. It is copied
    # out first, because the re-run deletes the steps after DRT — including the directory it came from.
    kept = p.build / "librelane" / "from-state.json"
    assert f"--with-initial-state {kept}" in argv
    assert kept.read_text() == '{"before": "detailed routing"}'
    assert (run / "48-openroad-detailedrouting").is_dir() and (run / "47-openroad-stamidpnr-3").is_dir()
    assert not (run / "81-misc-reportmanufacturability").exists()      # the stale tail is gone


@needs_librelane
def test_signoff_checks_the_finished_layout(env):
    """Re-checking a layout must not re-run the flow: it starts at the first check, from the last state."""
    tools.project_init("v", toolchain="asic", part="sky130A", top="top")
    p = config.Project.load("v")
    (p.root / "src" / "top.v").write_text("module top(input clk, output q); reg r; always @(posedge clk) r <= ~r; assign q = r; endmodule\n")
    with pytest.raises(config.ToolError, match="no finished layout"):          # nothing built yet
        asic.signoff_steps(p, p.design_files(), [])

    run = p.build / "librelane" / "runs" / "run"
    (run / "55-openroad-stapostpnr").mkdir(parents=True)
    (run / "55-openroad-stapostpnr" / "state_out.json").write_text('{"gds": "final/gds/top.gds"}')
    (run / "76-misc-reportmanufacturability").mkdir()
    (run / "76-misc-reportmanufacturability" / "state_out.json").write_text('{"final": true}')
    (run / "final" / "gds").mkdir(parents=True)
    (run / "final" / "gds" / "top.gds").write_text("gds")

    argv = " ".join(asic.signoff_steps(p, p.design_files(), [])[0].argv)
    assert "--from KLayout.XOR" in argv                                        # the first check after streamout
    assert f"--with-initial-state {run / '76-misc-reportmanufacturability' / 'state_out.json'}" in argv
    assert "--overwrite" not in argv                                          # the run it checks must survive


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
    assert b["stages_completed"] == ["rtl", "synth", "cts", "impl", "bitstream"]   # a full flow passes through cts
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
    q = tools.shuttle_check("g", shuttle="wafer.space/0p5x0p5")                                   # a counter is a few hundred um across
    assert q["ready"], q["checks"]
    assert {c["check"]: c["status"] for c in q["checks"]}["pdk"] == "pass"
    tools.write_file("g", "tb/tb.v", TIMING_TB)                                                  # delays really applied, as for sky130
    assert finished(tools.simulate("g", gate_level="functional", pass_regex="EARLY", fail_regex="LATE"))["ok"]
    t = finished(tools.simulate("g", gate_level="timing", pass_regex="LATE", fail_regex="EARLY|SDF ERROR"))
    assert t["ok"] and t["verdict"] == "pass", t["output_tail"]


# ------------------------------------------------------------------ violation details
MAGIC_RPT = """top
----------------------------------------
Metal1 spacing < 0.14um (met1.2)
----------------------------------------
10.000um 20.000um 10.500um 20.300um
11.000um 20.000um 11.400um 20.300um
----------------------------------------
Via must be enclosed (via.5a)
----------------------------------------
1.000um 2.000um 1.200um 2.200um
----------------------------------------
Rule without an id
----------------------------------------
5.0um 5.0um 6.0um 6.0um
----------------------------------------
"""
ANTENNA_RPT = """  Pin: _1_/A
  Net: net1
  Layer: met2
  Required ratio: 400.0
  Partial area ratio: 500.0 (VIOLATED)
  Pin: _2_/A
  Net: net2
  Layer: met5
  Required ratio: 3091.96
  Partial area ratio: 7298.29  VIOLATED
  Pin: _3_/A
  Net: net3
  Layer: met1
  Required ratio: 400.0
  Partial area ratio: 100.0  (MET)
"""
LVS_BAD = """Number of devices: 60                      |Number of devices: 61                      *** MISMATCH ***
Netlists do not match.
Final result: Netlists do not match.
"""


def test_drc_violations_are_grouped_by_rule_with_locations():
    rules = asic.parse_magic_drc(MAGIC_RPT)
    assert [(r["rule"], r["count"]) for r in rules] == [("met1.2", 2), ("via.5a", 1), ("Rule without an id", 1)]   # most first
    assert rules[0]["description"] == "Metal1 spacing < 0.14um (met1.2)"
    assert rules[0]["boxes_um"] == [[10.0, 20.0, 10.5, 20.3], [11.0, 20.0, 11.4, 20.3]]
    assert asic.parse_magic_drc("top\n----------------------------------------\n[INFO] COUNT: 0\n") == []
    many = "top\n" + "-" * 40 + "\nrule (r.1)\n" + "-" * 40 + "\n" + "1um 1um 2um 2um\n" * 9
    assert len(asic.parse_magic_drc(many)[0]["boxes_um"]) == asic.MAX_BOXES and asic.parse_magic_drc(many)[0]["count"] == 9


def test_antenna_violations_are_worst_first_and_met_checks_are_skipped():
    v = asic.parse_antenna_rpt(ANTENNA_RPT)
    assert [x["net"] for x in v] == ["net2", "net1"] and v[0]["ratio"] == 2.36 and v[0]["layer"] == "met5" and v[0]["pin"] == "_2_/A"


def test_lvs_verdict():
    ok = asic.parse_lvs_rpt("Netlists match uniquely.\nCell pin lists are equivalent.\nFinal result: Circuits match uniquely.\n")
    assert ok["matched"] and ok["verdict"] == "Final result: Circuits match uniquely."
    assert asic.parse_lvs_rpt("Circuits match uniquely with port errors.\nFinal result: Circuits match uniquely with port errors.\n")["matched"] is False
    bad = asic.parse_lvs_rpt(LVS_BAD)
    assert bad["matched"] is False and bad["verdict"] == "Final result: Netlists do not match." and len(bad["differences"]) == 2


def _fake_run(p, rd, metrics, stages=(), extra=None):
    """A LibreLane run directory with just what kiln reads."""
    done = {"rtl": "03-checker-linterrors", "synth": "09-checker-netlistassignstatements", "cts": "36-openroad-stamidpnr-1",
            "impl": "55-openroad-stapostpnr", "bitstream": "76-misc-reportmanufacturability"}
    for st in stages:
        (rd / done[st]).mkdir(parents=True, exist_ok=True)
        (rd / done[st] / "state_out.json").write_text("{}")
    (rd / "final").mkdir(parents=True, exist_ok=True)
    (rd / "final" / "metrics.json").write_text(json.dumps(metrics))
    for rel, text in (extra or {}).items():
        (rd / rel).parent.mkdir(parents=True, exist_ok=True)
        (rd / rel).write_text(text)


def test_violations_report_collects_rules_nets_and_hints(env):
    tools.project_init("a", toolchain="asic", template="counter")
    p = config.Project.load("a")
    clean = {**METRICS, "antenna__violating__nets": 0}
    _fake_run(p, asic.run_dir(p), clean, ("rtl", "synth", "impl", "bitstream"), {
        "63-magic-drc/reports/drc.magic.rpt": "top\n" + "-" * 40 + "\n[INFO] COUNT: 0\n",
        "46-openroad-checkantennas-1/reports/antenna.rpt": "[INFO ANT-0002] Found 0 net violations.\n"})
    assert asic.violations(p) == {"clean": True, "checked": ["drc", "antenna"]}
    shutil.rmtree(asic.run_dir(p))
    bad = {**METRICS, "route__drc_errors": 3, "design__lvs_net_difference__count": 2}
    _fake_run(p, asic.run_dir(p), bad, ("rtl", "synth", "impl", "bitstream"), {
        "63-magic-drc/reports/drc.magic.rpt": MAGIC_RPT, "46-openroad-checkantennas-1/reports/antenna.rpt": ANTENNA_RPT,
        "70-netgen-lvs/reports/lvs.netgen.rpt": LVS_BAD})
    v = asic.violations(p)
    assert v["clean"] is False and v["drc"]["count"] == 4 and v["drc"]["rules"][0]["rule"] == "met1.2" and "FP_CORE_UTIL" in " ".join(v["drc"]["hints"])
    assert v["antenna"]["count"] == 2 and "DRT_ANTENNA_REPAIR_ITERS" in " ".join(v["antenna"]["hints"])
    assert v["lvs"]["matched"] is False and v["lvs"]["counts"] == {"design__lvs_net_difference__count": 2}
    assert v["routing"]["count"] == 3
    assert tools.get_report("a", kind="violations")["parsed"]["clean"] is False
    shutil.rmtree(asic.run_dir(p))
    _fake_run(p, asic.run_dir(p), clean, ("rtl",))                                         # no signoff report at all
    assert "run build" in tools.get_report("a", kind="violations")["error"]


# ------------------------------------------------------------------ sweeps
def test_sweep_input_rules(env, monkeypatch):
    monkeypatch.setattr(asic, "_prefix", lambda: [])                                         # no LibreLane needed to build the command lines
    tools.project_init("a", toolchain="asic", template="counter")
    p = config.Project.load("a")
    ss = p.design_files()
    for variable, values, until in (("clock_mhz", [], "impl"), ("clock_mhz", list(range(1, 10)), "impl"), ("clock_mhz", [0], "impl"), ("FP_CORE_UTIL", [-5], "impl"),
                                    ("clock_mhz", [50, 50], "impl"), ("clock_mhz", [50, "x"], "impl"),
                                    ("clock_mhz", [50], "synth"), ("lower", [1], "impl"), ("DESIGN_NAME", [1], "impl"),
                                    ("clock_mhz", [float("nan")], "impl"), ("clock_mhz", [True], "impl")):
        with pytest.raises(tools.ToolError):
            asic.sweep_steps(p, ss, until, [], variable, values)
    with pytest.raises(tools.ToolError):                                                     # a value the config rejects
        asic.sweep_steps(p, ss, "impl", [], "clock_mhz", [-5])
    steps = asic.sweep_steps(p, ss, "impl", [], "FP_CORE_UTIL", [30, 40])
    assert [s.name for s in steps] == ["point0", "point1"] and all(s.ignore_failure for s in steps)
    assert json.loads((asic.sweep_dir(p, 1) / "config.json").read_text())["FP_CORE_UTIL"] == 40
    assert json.loads((asic.sweep_dir(p, 0) / "config.json").read_text())["FP_CORE_UTIL"] == 30
    assert config.Project.load("a").cfg["asic"] == {"FP_CORE_UTIL": 30}                      # the project itself is untouched
    assert tools.sweep("a", values=[1], until="rtl")["ok"] is False


def test_sweep_picks_the_best_passing_point(env):
    tools.project_init("a", toolchain="asic", template="counter")
    p = config.Project.load("a")
    full = ("rtl", "synth", "impl")
    fail = {**METRICS, "timing__setup_vio__count": 5}
    for i, (m, stages) in enumerate([(METRICS, full), (METRICS, full), (fail, full)]):
        _fake_run(p, asic.sweep_dir(p, i) / "runs" / "run", m, stages)
    r = asic.sweep_results(p, "clock_mhz", [50, 100, 200], "impl")
    assert [pt["passes"] for pt in r["points"]] == [True, True, False]
    assert r["best"]["value"] == 100                                                           # the fastest clock that passed, not the largest value
    # other variables: the smallest die that met timing; a smaller die that failed timing or never finished does not count
    for i, (m, stages) in enumerate([({**METRICS, "design__die__area": 3000}, full), ({**METRICS, "design__die__area": 1900}, full),
                                     ({**fail, "design__die__area": 1000}, full), (METRICS, ())]):
        shutil.rmtree(asic.sweep_dir(p, i), ignore_errors=True)
        rd = asic.sweep_dir(p, i) / "runs" / "run"
        _fake_run(p, rd, m, stages) if stages else rd.mkdir(parents=True)
    (asic.sweep_dir(p, 3) / "runs" / "run" / "error.log").write_text("[DPL-0036] Detailed placement failed.\n")
    r = asic.sweep_results(p, "FP_CORE_UTIL", [30, 40, 50, 95], "impl")
    assert r["best"]["value"] == 40 and r["best"]["die_area_um2"] == 1900
    assert [pt["reached"] for pt in r["points"]] == [True, True, True, False] and "DPL-0036" in r["points"][3]["error"]
    assert asic.sweep_results(p, "clock_mhz", [], "impl")["best"] is None


# ------------------------------------------------------------------ shuttle slots
def test_shuttle_check_against_a_slot(env):
    from kiln import shuttle

    tools.project_init("g", part="gf180mcuD", toolchain="asic", template="counter")
    p = config.Project.load("g")
    ok = {"antenna": "Passed", "lvs": "Passed", "drc": "Passed"}
    full = ["rtl", "synth", "impl", "bitstream"]

    def run(name, bbox, **kw):
        args = {"metrics": {"design__die__bbox": bbox}, "stages": full, "manufacturability": ok, "timing_met": True, "has_gds": True}
        args.update(kw)
        r = shuttle.check(p, name, **args)
        return r, {c["check"]: c for c in r["checks"]}

    r, c = run("wafer.space/0p5x0p5", "0.0 0.0 1000.0 1600.0")                              # inside the 1050 x 1650 core
    assert r["ready"] and c["die_size"]["status"] == "pass" and "core" in c["die_size"]["detail"]
    assert c["pad_ring_and_seal_ring"]["status"] == "not_checked"                            # never claimed as passed
    r, c = run("wafer.space/0p5x0p5", "0.0 0.0 1100.0 1600.0")                              # 50 um too wide
    assert not r["ready"] and c["die_size"]["status"] == "fail" and "DIE_AREA" in c["die_size"]["detail"]
    r, c = run("wafer.space/0p5x0p5", "0.0 0.0 1940.0 2530.0")
    assert r["ready"] and "whole slot" in c["die_size"]["detail"]
    r, c = run("wafer.space/1x1", "0.0 0.0 1000.0 1000.0", manufacturability={**ok, "lvs": "Failed"})
    assert not r["ready"] and c["signoff"]["status"] == "fail"
    r, c = run("wafer.space/1x1", "0.0 0.0 1000.0 1000.0", stages=["rtl", "synth"], has_gds=False, timing_met=False)
    assert {"flow", "gds", "timing"} <= {k for k, v in c.items() if v["status"] == "fail"}
    assert run("wafer.space/1x1", "0.0 0.0 1000.0 1000.0", timing_met=None)[1]["timing"]["status"] == "warn"
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0")                  # sky130A slot, gf180 project
    assert c["pdk"]["status"] == "fail" and c["top_module"]["status"] == "fail" and c["die_size"]["status"] == "pass"
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 1000.0 1000.0")
    assert c["die_size"]["status"] == "fail"                                                 # a fixed die must match exactly
    # a wrapper named right with 308 ports cannot sit in a 38-pad ring: the name check alone would pass it
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0", metrics={"design__die__bbox": "0.0 0.0 2920.0 3520.0",
                                                                                   "design__io": 308})
    assert c["io_pins"]["status"] == "fail" and "308" in c["io_pins"]["detail"] and "38" in c["io_pins"]["detail"]
    assert not r["ready"]
    # Caravel's own port list: ~637 bits, but only io_in/io_out/io_oeb reach the 38 pads, one pad three ways
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0", metrics={"design__die__bbox": "0.0 0.0 2920.0 3520.0",
                                                                                   "design__io": 637}, pads=38)
    assert c["io_pins"]["status"] == "pass" and "637" in c["io_pins"]["detail"] and "38" in c["io_pins"]["detail"]
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0", metrics={"design__die__bbox": "0.0 0.0 2920.0 3520.0",
                                                                                   "design__io": 637}, pads=64)
    assert c["io_pins"]["status"] == "fail"                                                  # still a limit, even with pads
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0", metrics={"design__die__bbox": "0.0 0.0 2920.0 3520.0",
                                                                                   "design__io": 38})
    assert c["io_pins"]["status"] == "pass"
    # no final DEF: the port names are unknown, so a Caravel top's 637 bits must not be read as a failure
    r, c = run("chipignite/user_project_wrapper", "0.0 0.0 2920.0 3520.0", stages=["rtl", "synth"], has_gds=False,
               metrics={"design__die__bbox": "0.0 0.0 2920.0 3520.0", "design__io": 637})
    assert c["io_pins"]["status"] == "warn" and "637" in c["io_pins"]["detail"] and not r["ready"]
    assert c["flow"]["status"] == "fail"
    with pytest.raises(tools.ToolError):
        shuttle.slot("nope")
    assert shuttle.core_config("wafer.space/0p5x0p5") == {"FP_SIZING": "absolute", "DIE_AREA": [0, 0, 1050, 1650]}
    assert shuttle.SLOTS["wafer.space/1x1"].core_mm2 == 12.93 and shuttle.SLOTS["wafer.space/0p5x0p5"].core_mm2 == 1.73


def test_pad_pins_reads_the_caravel_port_list(env, tmp_path):
    from kiln import shuttle

    def make(names, root):
        d = root / "final" / "def"
        d.mkdir(parents=True)
        pins = "".join(f"    - {n} + NET {n} + DIRECTION INPUT + USE SIGNAL\n" for n in names)
        (d / "user_project_wrapper.def").write_text(f"DEF\nPINS 2 ;\n{pins}END PINS\nEND DEF\n")
        return root

    caravel = make([f"io_in[{i}]" for i in range(38)] + [f"io_out[{i}]" for i in range(38)]
                   + [f"io_oeb[{i}]" for i in range(38)] + [f"la_data_in[{i}]" for i in range(128)]
                   + [f"wbs_dat_i[{i}]" for i in range(32)], tmp_path / "c")
    assert shuttle.pad_pins(caravel) == 38                                     # one pad three ways, not 114
    plain = make([f"x_data[{i}]" for i in range(32)] + ["clk", "rst"], tmp_path / "p")
    assert shuttle.pad_pins(plain) is None                                     # every port is a pin of the design
    assert shuttle.pad_pins(tmp_path / "missing") is None


def test_shuttle_tool_inputs(env):
    tools.project_init("a", toolchain="asic", template="counter")
    assert "wafer.space/1x1" in tools.shuttle_check("a")["shuttles"]
    assert "no asic build" in tools.shuttle_check("a", shuttle="wafer.space/1x1")["error"]
    assert tools.list_parts(toolchain="asic")["shuttles"]["chipignite/user_project_wrapper"]["top_module"] == "user_project_wrapper"
    tools.project_init("v", template="counter")
    assert "toolchain asic" in tools.shuttle_check("v", shuttle="wafer.space/1x1")["error"]
    assert "toolchain asic" in tools.sweep("v", values=[1])["error"]


@needs_librelane
def test_real_sweeps(env):
    assert tools.project_init("w", toolchain="asic", template="counter")["ok"]
    r = finished(tools.sweep("w", variable="clock_mhz", values=[100, 1000]))
    assert r["ok"], r
    by = {pt["value"]: pt for pt in r["points"]}
    assert by[100]["passes"] and by[1000]["reached"] and by[1000]["timing_met"] is False and not by[1000]["passes"]   # 1 GHz: finishes, misses timing
    assert by[100]["wns_ns"] > 0 > by[1000]["wns_ns"] and r["best"]["value"] == 100
    assert not (env / "w" / "build" / "librelane").exists()                                       # the normal build directory is untouched
    r = finished(tools.sweep("w", variable="FP_CORE_UTIL", values=[30, 95]))                     # 95 % cannot be placed
    assert r["ok"], r                                                                             # a failing point is not a failed sweep
    assert r["points"][0]["passes"] and not r["points"][1]["passes"] and r["best"]["value"] == 30
    assert r["points"][1]["reached"] is False and "PDN-0185" in r["points"][1]["error"]          # the error of the run that failed
