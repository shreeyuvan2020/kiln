"""The open-source ECP5 backend (yosys + nextpnr-ecp5): parsers on nextpnr/yosys output, config rules,
and, when the tools are installed, the real flow end to end."""
import shutil

import pytest

from viviendo import config, ecp5, parse, tools

REAL_TOOLS = all(shutil.which(t) for t in ("yosys", "nextpnr-ecp5", "ecppack", "iverilog", "vvp"))
needs_tools = pytest.mark.skipif(not REAL_TOOLS, reason="needs yosys, nextpnr-ecp5, ecppack and iverilog")

# shape of nextpnr-ecp5's --report (0.7): two clock domains, one async path
PNR = {
    "utilization": {"TRELLIS_COMB": {"available": 24288, "used": 44}, "TRELLIS_FF": {"available": 24288, "used": 30},
                    "DP16KD": {"available": 56, "used": 0}, "ALU54B": {"available": 14, "used": 0}},
    "fmax": {"$glbnet$clk": {"achieved": 80.0, "constraint": 100.0},        # fails: needs 10 ns, has 12.5 ns
             "$glbnet$slow": {"achieved": 400.0, "constraint": 50.0}},
    "critical_paths": [
        {"from": "posedge $glbnet$clk", "to": "posedge $glbnet$clk", "path": [
            {"type": "clk-to-q", "delay": 0.5, "from": {"cell": "a_FF", "port": "CLK"}, "to": {"cell": "a_FF", "port": "Q"}},
            {"type": "routing", "delay": 1.0, "from": {"cell": "a_FF", "port": "Q"}, "to": {"cell": "b_LUT", "port": "A"}},
            {"type": "logic", "delay": 2.0, "from": {"cell": "b_LUT", "port": "A"}, "to": {"cell": "b_LUT", "port": "F"}},
            {"type": "routing", "delay": 8.5, "from": {"cell": "b_LUT", "port": "F"}, "to": {"cell": "c_FF", "port": "DI"}},
            {"type": "setup", "delay": 0.5, "from": {"cell": "c_FF", "port": "DI"}, "to": {"cell": "c_FF", "port": "DI"}}]},
        {"from": "posedge $glbnet$clk", "to": "<async>", "path": [
            {"type": "clk-to-q", "delay": 0.5, "from": {"cell": "c_FF", "port": "CLK"}, "to": {"cell": "c_FF", "port": "Q"}}]},
    ],
}


def test_timing_slack_and_fail_come_from_fmax_and_constraint():
    t = ecp5.parse_timing(PNR)
    by = {c["clock"]: c for c in t["clocks"]}
    assert by["$glbnet$clk"]["slack_ns"] == -2.5 and by["$glbnet$clk"]["met"] is False   # 10.0 - 12.5
    assert by["$glbnet$slow"]["slack_ns"] == 17.5 and by["$glbnet$slow"]["met"] is True  # 20.0 - 2.5
    assert t["wns_ns"] == -2.5 and t["timing_met"] is False
    assert ecp5.parse_timing({})["timing_met"] is None


def test_paths_and_utilization_have_the_vivado_shapes():
    sync, async_ = ecp5.parse_paths(PNR)
    assert (sync["source"], sync["destination"]) == ("a_FF", "c_FF")
    assert sync["data_path_delay_ns"] == 12.5 and sync["logic_ns"] == 3.0 and sync["route_ns"] == 9.5
    assert sync["logic_levels"] == 1 and sync["slack_ns"] == -2.5 and sync["met"] is False
    assert async_["unconstrained"] and async_["slack_ns"] is None
    u = ecp5.parse_utilization(PNR)
    assert u["TRELLIS_FF"] == {"used": 30, "available": 24288, "util_pct": 0.12}
    assert "DP16KD" in u and "ALU54B" not in u           # key resources are kept even when unused


def test_yosys_stat_and_messages():
    stat = "=== top ===\n\n   Number of cells:                 48\n     CCU2C                          16\n     LUT4                            2\n     TRELLIS_FF                     30\n"
    assert ecp5.parse_stat(stat) == {"CCU2C": 16, "LUT4": 2, "TRELLIS_FF": 30}
    log = ("bad.v:2: ERROR: syntax error, unexpected ';'\nWarning: Wire top.\\q is used but has no driver.\n"
           "t.v:5: warning: implicit definition of wire 'x'.\nt.v:7: error: Unable to bind wire/reg/memory `nope' in `top'\n"
           "ERROR: IO 'rst' is unconstrained in LPF\nbad.v:2: ERROR: syntax error, unexpected ';'\n")
    m = ecp5.parse_messages(log)
    assert m["counts"] == {"errors": 3, "critical_warnings": 0, "warnings": 2}          # the repeated line counts once
    assert m["errors"][0] == {"id": None, "message": "syntax error, unexpected ';'", "file": "bad.v", "line": 2}
    assert m["errors"][1]["line"] == 7 and "file" not in m["errors"][2]


def test_stages_completed_stop_at_the_failed_step():
    log = "@@STEP yosys\nok\n@@STEP nextpnr\nERROR: boom\n"
    assert ecp5.stages_completed(log, False, "impl") == ["synth"]
    assert ecp5.stages_completed(log, True, "impl") == ["synth", "impl"]
    assert ecp5.stages_completed("@@STEP yosys\n", True, "rtl") == ["rtl"]


def test_part_names():
    assert ecp5.parse_part("25k-CABGA256-6") == ("25k", "CABGA256", "6")
    assert ecp5.parse_part("um5g-85k-CABGA756") == ("um5g-85k", "CABGA756", "6")        # default speed grade
    for bad in ("", "25k", "xc7a35t", "25k-CABGA256-9", "30k-CABGA256", "25k-CABGA256-6; rm"):
        with pytest.raises(tools.ToolError):
            ecp5.parse_part(bad)


def test_config_rules_for_the_ecp5_toolchain(env):
    assert tools.project_init("e", toolchain="ecp5", template="counter")["ok"]
    cfg = tools.get_config("e")
    assert cfg["config"]["part"] == "25k-CABGA256-6" and not cfg["config"]["out_of_context"]
    assert cfg["constraints"] == ["constraints/clock.lpf"]
    assert tools.set_config("e", {"part": "xc7a35ticsg324-1L"})["ok"] is False          # a Vivado part name
    assert tools.set_config("e", {"toolchain": "quartus"})["ok"] is False
    assert tools.set_config("e", {"clock_mhz": -5})["ok"] is False
    assert tools.set_config("e", {"clock_mhz": 48.5})["ok"]
    (env / "e" / "constraints" / "clock.xdc").write_text("create_clock -period 10 [get_ports clk]\n")
    assert tools.set_config("e", {"constraints": ["constraints/clock.xdc"]})["ok"]
    assert "must be .lpf" in tools.get_config("e")["error"]                              # .xdc is the Vivado format
    tools.set_config("e", {"constraints": None})
    assert tools.set_config("e", {"out_of_context": True})["ok"]
    assert "out_of_context" in tools.build("e", until="synth")["error"]
    assert tools.run_tcl("e", "puts hi")["ok"] is False
    assert tools.list_parts(toolchain="ecp5")["devices"][:2] == ["12k", "25k"]


@needs_tools
def test_real_flow_counter_sim_build_and_errors(env):
    assert tools.environment_info(toolchain="ecp5")["ecp5_found"]
    assert tools.project_init("c", toolchain="ecp5", template="counter")["ok"]
    assert tools.check_syntax("c")["ok"]
    sim = tools.simulate("c")
    assert sim["ok"] and sim["verdict"] == "pass"

    b = tools.build("c", until="bitstream")
    assert b["ok"], b
    assert b["stages_completed"] == ["synth", "impl", "bitstream"] and "build/top.bit" in b["artifacts"]
    assert b["results"]["route_utilization"]["TRELLIS_FF"]["used"] == 8                 # the 8-bit count register
    assert b["results"]["timing"]["timing_met"] is True                                 # 8-bit counter at 100 MHz
    paths = tools.get_report("c", kind="timing_paths")["parsed"]
    assert paths[0]["source"] and paths[0]["logic_levels"] >= 0
    assert tools.get_report("c", kind="utilization", stage="synth")["parsed"]["TRELLIS_FF"] == 8
    assert tools.get_report("c", kind="power")["ok"] is False

    # a clock far beyond the device: the build finishes but timing is flagged
    tools.set_config("c", {"clock_mhz": 2000})
    (env / "c" / "constraints" / "clock.lpf").write_text("")
    r = tools.build("c", until="impl")
    assert r["ok"] and r["results"]["timing"]["timing_met"] is False and "NOT met" in r["hint"]

    # errors come back with file and line
    tools.write_file("c", "src/top.v", "module top(input clk, output q);\n  assign q = ;\nendmodule\n")
    for res in (tools.check_syntax("c"), tools.build("c", until="synth")):
        assert res["ok"] is False
        assert any(e.get("file") == "src/top.v" and e.get("line") == 2 for e in res["messages"]["errors"]), res["messages"]
    tools.write_file("c", "src/top.v", "module top(input clk, output q);\n  assign q = nope;\nendmodule\n")
    assert tools.build("c", until="rtl")["ok"] is False                                  # undeclared wire is an error


@needs_tools
def test_real_failing_testbench_is_reported(env):
    tools.project_init("f", toolchain="ecp5", template="counter")
    tb = (env / "f" / "tb" / "tb.v")
    tb.write_text(tb.read_text().replace("8'd10", "8'd11"))
    r = tools.simulate("f")
    assert r["ok"] is False and r["verdict"] == "fail"
