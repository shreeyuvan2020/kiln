"""The asic backend (LibreLane, sky130A): parsers on LibreLane's own outputs, config rules, and, when LibreLane is
installed (LIBRELANE_DIR or `librelane` on PATH), the real flow end to end."""
import json
import os
import shutil
from pathlib import Path

import pytest

from viviendo import asic, config, tools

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
    assert tools.list_parts(toolchain="asic")["examples"] == ["sky130A"]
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
