"""The open-source backends (yosys + nextpnr for ecp5, ice40, gowin): parsers on nextpnr/yosys output, config
rules, and, when the tools are installed, the real flows end to end."""
import shutil

import pytest

from kiln import config, oss, tools

def have(name: str) -> bool:
    return all(shutil.which(t) for t in oss.required_tools(oss.family(name)))


needs_ecp5 = pytest.mark.skipif(not have("ecp5"), reason="needs yosys, nextpnr-ecp5, ecppack and iverilog")
needs_ice40 = pytest.mark.skipif(not have("ice40"), reason="needs yosys, nextpnr-ice40, icepack and iverilog")
needs_gowin = pytest.mark.skipif(not have("gowin"), reason="needs yosys, nextpnr-gowin, gowin_pack (apycula) and iverilog")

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
    t = oss.parse_timing(PNR)
    by = {c["clock"]: c for c in t["clocks"]}
    assert by["$glbnet$clk"]["slack_ns"] == -2.5 and by["$glbnet$clk"]["met"] is False   # 10.0 - 12.5
    assert by["$glbnet$slow"]["slack_ns"] == 17.5 and by["$glbnet$slow"]["met"] is True  # 20.0 - 2.5
    assert t["wns_ns"] == -2.5 and t["timing_met"] is False
    assert (t["fmax_mhz"], t["target_mhz"]) == (80.0, 100.0)      # the slowest clock, next to what it had to reach
    assert oss.parse_timing({})["timing_met"] is None


def test_pins_say_whether_the_bitstream_has_a_pin_assignment(env):
    from kiln import tools

    assert tools.project_init("p", toolchain="ecp5", part="25k-CABGA256-6", top="top", template="counter")["ok"]
    p = config.Project.load("p")
    # the counter template's .lpf sets only FREQUENCY, which is not a pin assignment
    assert oss.pins(p)["assigned"] is False and "cannot be programmed meaningfully" in oss.pins(p)["note"]
    tools.write_file("p", "constraints/pins.lpf", 'LOCATE COMP "clk" SITE "P3";\nLOCATE COMP "q" SITE "P4";\n')
    pins = oss.pins(p)
    assert pins["assigned"] is True and pins["assigned_pins"] == 2 and "check the bitstream's pins" in pins["note"]


def test_paths_and_utilization_have_the_vivado_shapes():
    sync, async_ = oss.parse_paths(PNR)
    assert (sync["source"], sync["destination"]) == ("a_FF", "c_FF")
    assert sync["data_path_delay_ns"] == 12.5 and sync["logic_ns"] == 3.0 and sync["route_ns"] == 9.5
    assert sync["logic_levels"] == 1 and sync["slack_ns"] == -2.5 and sync["met"] is False
    assert async_["unconstrained"] and async_["slack_ns"] is None
    u = oss.parse_utilization(PNR, oss.FAMILIES["ecp5"].key_resources)
    assert u["TRELLIS_FF"] == {"used": 30, "available": 24288, "util_pct": 0.12}
    assert "DP16KD" in u and "ALU54B" not in u           # key resources are kept even when unused


def test_yosys_stat_and_messages():
    stat = "=== top ===\n\n   Number of cells:                 48\n     CCU2C                          16\n     LUT4                            2\n     TRELLIS_FF                     30\n"
    assert oss.parse_stat(stat) == {"CCU2C": 16, "LUT4": 2, "TRELLIS_FF": 30}
    log = ("bad.v:2: ERROR: syntax error, unexpected ';'\nWarning: Wire top.\\q is used but has no driver.\n"
           "t.v:5: warning: implicit definition of wire 'x'.\nt.v:7: error: Unable to bind wire/reg/memory `nope' in `top'\n"
           "ERROR: IO 'rst' is unconstrained in LPF\nbad.v:2: ERROR: syntax error, unexpected ';'\n")
    m = oss.parse_messages(log)
    assert m["counts"] == {"errors": 3, "critical_warnings": 0, "warnings": 2}          # the repeated line counts once
    assert m["errors"][0] == {"id": None, "message": "syntax error, unexpected ';'", "file": "bad.v", "line": 2}
    assert m["errors"][1]["line"] == 7 and "file" not in m["errors"][2]


def test_stages_completed_stop_at_the_failed_step():
    log = "@@STEP yosys\nok\n@@STEP nextpnr\nERROR: boom\n"
    assert oss.stages_completed(log, False, "impl") == ["synth"]
    assert oss.stages_completed(log, True, "impl") == ["synth", "impl"]
    assert oss.stages_completed("@@STEP yosys\n", True, "rtl") == ["rtl"]


def test_part_names():
    assert oss.parse_part("ecp5", "25k-CABGA256-6") == ("25k", "CABGA256", "6")
    assert oss.parse_part("ecp5", "um5g-85k-CABGA756") == ("um5g-85k", "CABGA756", "6")   # default speed grade
    assert oss.parse_part("ice40", "up5k-sg48") == ("up5k", "sg48")
    assert oss.parse_part("gowin", "GW1N-9C:GW1NR-LV9QN88PC6/I5") == ("GW1N-9C", "GW1NR-LV9QN88PC6/I5")
    bad = {"ecp5": ("", "25k", "xc7a35t", "25k-CABGA256-9", "30k-CABGA256", "25k-CABGA256-6; rm", "up5k-sg48"),
           "ice40": ("", "up5k", "up5k-", "up9k-sg48", "up5k-sg48; rm", "25k-CABGA256-6"),
           "gowin": ("", "GW1N-9C", "GW1NR-LV9QN88PC6/I5", "GW1N-9C:GW1NR LV9", "GW1N-9C:x; rm -rf /")}
    for tc, parts in bad.items():
        for part in parts:
            with pytest.raises(tools.ToolError):
                oss.parse_part(tc, part)


def test_every_toolchain_has_a_family_and_vice_versa():
    assert set(config.TOOLCHAINS) == {"vivado", "asic", *oss.FAMILIES}
    for name, f in oss.FAMILIES.items():
        assert f.name == name and f.constraints.startswith(".") and f.bit_ext.startswith(".")
        for example in f.examples:
            oss.parse_part(name, example)                                  # the documented examples are valid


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
    # the family's primitive library is read before hierarchy, so a design can instantiate EHXPLLL
    # without declaring the blackbox itself
    script = oss.yosys_script(config.Project.load("e"), config.Project.load("e").design_files(), "synth")
    assert script.splitlines()[0].startswith("read_verilog -lib +/ecp5/cells_bb.v")
    assert script.index("read_verilog -lib") < script.index("hierarchy -check")
    assert tools.list_parts(toolchain="ice40")["devices"][-1] == "u4k" and "examples" in tools.list_parts(toolchain="gowin")


@needs_ecp5
def test_real_flow_counter_sim_build_and_errors(env):
    assert tools.environment_info(toolchain="ecp5")["tools_found"]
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


@needs_ecp5
def test_real_failing_testbench_is_reported(env):
    tools.project_init("f", toolchain="ecp5", template="counter")
    tb = (env / "f" / "tb" / "tb.v")
    tb.write_text(tb.read_text().replace("8'd10", "8'd11"))
    r = tools.simulate("f")
    assert r["ok"] is False and r["verdict"] == "fail"


COUNTER = "module top(input clk, input rst, output reg [7:0] count);\n  always @(posedge clk) if (rst) count <= 0; else count <= count + 1;\nendmodule\n"


def _counter_flow(env, toolchain, bit_ext, ff_name):  # ff_name: the nextpnr resource that counts logic cells
    assert tools.project_init("m", toolchain=toolchain, template="counter")["ok"]
    assert tools.environment_info(toolchain=toolchain)["tools_found"]
    cfg = tools.get_config("m")
    assert cfg["config"]["toolchain"] == toolchain and cfg["config"]["part"] == oss.FAMILIES[toolchain].examples[0]
    assert tools.check_syntax("m")["ok"]
    sim = tools.simulate("m")
    assert sim["ok"] and sim["verdict"] == "pass"
    b = tools.build("m", until="bitstream")
    assert b["ok"], b
    assert b["stages_completed"] == ["synth", "impl", "bitstream"] and f"build/top{bit_ext}" in b["artifacts"]
    assert (env / "m" / "build" / f"top{bit_ext}").stat().st_size > 100
    r = b["results"]
    assert 8 <= r["route_utilization"][ff_name]["used"] <= 24                            # 8 state bits need 8 cells; carry/reset a few more
    assert r["timing"]["timing_met"] is True and "warning" not in r["timing"]            # 100 MHz is easy for all three
    assert tools.get_report("m", kind="utilization")["parsed"][ff_name]["used"] == r["route_utilization"][ff_name]["used"]
    assert tools.get_report("m", kind="timing_paths")["parsed"]
    # a syntax error comes back with file and line from every step that parses sources
    tools.write_file("m", "src/top.v", "module top(input clk, output q);\n  assign q = ;\nendmodule\n")
    for res in (tools.check_syntax("m"), tools.build("m", until="synth")):
        assert res["ok"] is False
        assert any(e.get("file") == "src/top.v" and e.get("line") == 2 for e in res["messages"]["errors"]), res["messages"]
    # no clock constraint, no clock_mhz: timing is not judged
    tools.write_file("m", "src/top.v", COUNTER)
    tools.set_config("m", {"clock_mhz": None, "constraints": ["constraints/none"]})
    t = tools.build("m", until="impl")["results"]["timing"]
    assert t["timing_met"] is None and "No clock constraint" in t["warning"]


@needs_ice40
def test_real_ice40_flow(env):
    _counter_flow(env, "ice40", ".bin", "ICESTORM_LC")


@needs_gowin
def test_real_gowin_flow(env):
    _counter_flow(env, "gowin", ".fs", "SLICE")


def test_program_device_rules_for_open_source_toolchains(env):
    tools.project_init("p", toolchain="ice40", template="counter")
    assert "build" in tools.program_device("p", confirm=True, board="x")["error"]       # nothing built yet
    (env / "p" / "build").mkdir(exist_ok=True)
    (env / "p" / "build" / "top.bin").write_bytes(b"x" * 8)
    assert "board" in tools.program_device("p", confirm=True)["error"]                  # which board?
    assert tools.program_device("p", confirm=True, board="a; rm")["ok"] is False
    assert tools.program_device("p", bitstream="build/top.bit", confirm=True, board="x")["ok"] is False  # wrong extension
