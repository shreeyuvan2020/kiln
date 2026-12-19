import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import calls
from kiln import tools


def test_environment_info_finds_fake_vivado():
    r = tools.environment_info()
    assert r["vivado_found"] and "fake" in r["version"]


def test_environment_info_reports_missing_vivado(monkeypatch):
    monkeypatch.setenv("VIVADO_BIN", "/nonexistent/vivado")
    r = tools.environment_info()
    assert r["ok"] and r["vivado_found"] is False and "VIVADO_BIN" in r["problem"]


def test_finds_newest_install_in_old_and_2025_layouts(tmp_path, monkeypatch):
    from kiln import vivado

    for rel in ("Xilinx/Vivado/2024.2/bin", "Xilinx/2025.2/Vivado/bin", "Xilinx/2025.1/Vivado/bin"):
        exe = tmp_path / rel / "vivado"
        exe.parent.mkdir(parents=True)
        exe.write_text("")
    monkeypatch.delenv("VIVADO_BIN")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert vivado.find_vivado() == tmp_path / "Xilinx/2025.2/Vivado/bin/vivado"


def test_counter_template_full_flow(env, counter):
    assert tools.check_syntax(counter)["ok"]
    sim = tools.simulate(counter)
    assert sim["ok"] and sim["verdict"] == "pass"
    assert (env / counter / "build" / "sim" / "dump").is_dir()   # compare_vectors' default actual_dir

    b = tools.build(counter, until="impl")
    assert b["ok"], b
    assert b["stages_completed"] == ["synth", "impl"]
    assert b["results"]["synth_utilization"]["Slice LUTs"]["used"] == 12
    assert b["results"]["timing"] == {"stage": "route", "wns_ns": 3.456, "tns_ns": 0.0, "tns_failing_endpoints": 0,
                                      "tns_total_endpoints": 17, "whs_ns": 0.123, "ths_ns": 0.0, "ths_failing_endpoints": 0,
                                      "ths_total_endpoints": 17, "timing_met": True}
    assert b["results"]["power"]["Total On-Chip Power (W)"] == 0.072
    back = tools.results(counter)                                    # the same numbers, read from disk
    assert back["ok"] and back["timing"]["wns_ns"] == 3.456 and back["power"]["Total On-Chip Power (W)"] == 0.072
    assert b["messages"]["counts"]["warnings"] == 1
    assert "build/post_route.dcp" in b["artifacts"]
    log = calls(env, counter)
    assert any(l.startswith("synth_design -top top -part xc7a35ticsg324-1L -mode out_of_context") for l in log)
    assert [l.split()[0] for l in log if l.split()[0] in ("opt_design", "place_design", "phys_opt_design", "route_design")] == [
        "opt_design", "place_design", "phys_opt_design", "route_design"]
    assert any(l.startswith("read_xdc") and l.endswith("constraints/clock.xdc}") or "clock.xdc" in l for l in log)


def test_out_of_context_cannot_make_bitstream(counter):
    r = tools.build(counter, until="bitstream")
    assert r["ok"] is False and "out_of_context" in r["error"]


def test_bitstream_for_normal_project(env):
    tools.project_init("b", part="xc7a35ticsg324-1L", top="blink")
    tools.write_file("b", "src/blink.v", "module blink(input clk, output led); assign led = clk; endmodule\n")
    tools.write_file("b", "constraints/pins.xdc", "create_clock -period 10 [get_ports clk]\n")
    r = tools.build("b")
    assert r["ok"], r
    assert r["stages_completed"] == ["synth", "impl", "bitstream"]
    assert "build/blink.bit" in r["artifacts"]


def test_syntax_error_has_file_and_line(env, counter):
    tools.write_file(counter, "src/top.v", "module top;\n\nSYNTAXERROR\nendmodule\n")
    r = tools.check_syntax(counter)
    assert r["ok"] is False and r["status"] == "failed"
    assert r["messages"]["errors"][0]["file"] == "src/top.v" and r["messages"]["errors"][0]["line"] == 3


def test_build_failure_is_reported_not_swallowed(env, counter):
    tools.write_file(counter, "src/top.v", "module top;\n\nSYNTAXERROR\nendmodule\n")
    r = tools.build(counter, until="synth")
    assert r["ok"] is False and r["status"] == "failed"
    assert r["messages"]["fatal"] == "read_verilog failed"
    assert r["messages"]["errors"][0]["file"] == "src/top.v"
    assert r["stages_completed"] == []


def test_failed_rebuild_does_not_leave_stale_reports(env, counter):
    assert tools.build(counter, until="synth")["ok"]
    tools.write_file(counter, "src/top.v", "SYNTAXERROR\n")
    r = tools.build(counter, until="synth")
    assert r["ok"] is False and r["results"] == {} and r["artifacts"] == []


def test_timing_failure_is_flagged(env, counter, monkeypatch):
    monkeypatch.setenv("FAKE_TIMING_FAIL", "1")
    r = tools.build(counter, until="impl")
    assert r["ok"] is True
    assert r["results"]["timing"]["timing_met"] is False and r["results"]["timing"]["wns_ns"] == -1.234
    assert "NOT met" in r["hint"]


def test_generics_defines_and_directives_reach_the_tool(env, counter):
    tools.set_config(counter, {"generics": {"WIDTH": 16}, "defines": {"SYNTH": 1},
                               "directives": {"synth": "RuntimeOptimized", "route": "Explore"}, "flatten_hierarchy": "none"})
    assert tools.build(counter, until="impl")["ok"]
    log = calls(env, counter)
    synth = next(l for l in log if l.startswith("synth_design"))
    for frag in ("-generic WIDTH=16", "-verilog_define SYNTH=1", "-directive RuntimeOptimized", "-flatten_hierarchy none"):
        assert frag in synth
    assert "route_design -directive Explore" in log
    assert tools.simulate(counter)["ok"]
    xelab = (env / counter / "build/sim/fake_xelab_args.txt").read_text()
    assert "-generic_top WIDTH=16" in xelab and "--timescale 1ns/1ps" in xelab


def test_simulation_verdicts(env, counter):
    tb = (env / counter / "tb/tb.v").read_text()
    tools.write_file(counter, "tb/tb.v", tb + "// FORCE_FAIL\n")
    r = tools.simulate(counter)
    assert r["ok"] is False and r["verdict"] == "fail" and "FAIL: count=3, expected 10" in r["failure_lines"]
    tools.write_file(counter, "tb/tb.v", tb + "// FORCE_NOVERDICT\n")
    r = tools.simulate(counter)
    assert r["ok"] is False and r["verdict"] == "no_verdict"
    tools.write_file(counter, "tb/tb.v", tb)
    r = tools.simulate(counter, pass_regex="never matches")
    assert r["ok"] is False and r["verdict"] == "no_verdict"


def test_simulate_needs_a_testbench(env):
    tools.project_init("e", part="xc7a35ticsg324-1L")
    tools.write_file("e", "src/top.v", "module top; endmodule\n")
    r = tools.simulate("e")
    assert r["ok"] is False and "testbench" in r["error"]


def test_get_report_cached_generated_and_missing(env, counter):
    r = tools.get_report(counter, kind="utilization", stage="route")
    assert r["ok"] is False and "build" in r["error"]
    assert tools.build(counter, until="impl")["ok"]
    cached = tools.get_report(counter, kind="utilization", stage="route")
    assert cached["parsed"]["Slice LUTs"]["used"] == 12 and "job_id" not in cached
    gen = tools.get_report(counter, kind="timing_paths", n=3)
    assert gen["ok"] and "job_id" in gen
    assert gen["parsed"][0]["slack_ns"] == 7.866 and gen["parsed"][0]["logic_levels"] == 2
    assert any(l.startswith("open_checkpoint") and "post_route.dcp" in l for l in calls(env, counter))
    assert any(l.startswith("report_timing -max_paths 3") for l in calls(env, counter))
    assert tools.get_report(counter, kind="bogus")["ok"] is False


def test_run_tcl_and_disable_switch(env, counter, monkeypatch):
    r = tools.run_tcl(counter, "puts hello_from_user_tcl\nputs {braces { ok }}")
    assert r["ok"] and "hello_from_user_tcl" in r["output"] and "braces { ok }" in r["output"]
    bad = tools.run_tcl(counter, "error {nope}")
    assert bad["ok"] is False and bad["messages"]["fatal"] == "nope"
    monkeypatch.setenv("KILN_DISABLE_RUN_TCL", "1")
    assert tools.run_tcl(counter, "puts x")["ok"] is False


def test_list_parts():
    r = tools.list_parts("xc7a35t*")
    assert r["parts"] == ["xc7a35ticsg324-1L", "xc7a35tcpg236-1"]
    assert tools.list_parts("x; exec rm")["ok"] is False


def test_background_job_poll_and_busy_and_cancel(env, counter, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "30")
    first = tools.build(counter, until="synth", wait_seconds=0)
    assert first["status"] == "running"
    busy = tools.build(counter, until="synth", wait_seconds=0)
    assert busy["ok"] is False and "already running" in busy["error"]
    assert tools.job_status(first["job_id"])["status"] == "running"
    t = time.time()
    done = tools.cancel_job(first["job_id"])
    assert done["status"] == "cancelled" and done["ok"] is False and time.time() - t < 10
    assert tools.job_status(first["job_id"])["status"] == "cancelled"
    monkeypatch.delenv("FAKE_SLEEP")
    assert tools.build(counter, until="synth")["ok"]


def test_job_polling_returns_final_result(env, counter, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "1")
    first = tools.build(counter, until="synth", wait_seconds=0)
    assert first["status"] == "running"
    rec = env / counter / "build" / "jobs" / f"{first['job_id']}.json"
    assert json.loads(rec.read_text())["status"] == "running"        # readable by another process
    final = tools.job_status(first["job_id"], wait_seconds=30)
    assert final["ok"] and final["status"] == "succeeded" and final["stages_completed"] == ["synth"]
    assert json.loads(rec.read_text())["status"] == "succeeded"


def test_job_status_reads_a_record_from_another_process(env):
    d = env / "p" / "build" / "jobs"
    d.mkdir(parents=True)
    (d / "abc12345.json").write_text(json.dumps({
        "job_id": "abc12345", "kind": "build", "status": "succeeded", "started": 1.0, "ended": 2.0,
        "elapsed_seconds": 1.0, "log": "build/logs/build-abc12345.log", "pid": None, "host_pid": 1, "ok": True}))
    r = tools.job_status("abc12345")
    assert r["ok"] is True and r["status"] == "succeeded" and "another kiln process" in r["note"]


def test_job_status_says_when_the_process_that_ran_it_died(env):
    d = env / "p" / "build" / "jobs"
    d.mkdir(parents=True)
    (d / "dead1234.json").write_text(json.dumps({
        "job_id": "dead1234", "kind": "build", "status": "running", "host_pid": 2 ** 22 + 1}))  # above pid_max
    r = tools.job_status("dead1234")
    assert "ended without finishing" in r["status"]


def test_job_status_names_an_orphaned_eda_process(env):
    d = env / "p" / "build" / "jobs"
    d.mkdir(parents=True)
    (d / "orph1234.json").write_text(json.dumps({
        "job_id": "orph1234", "kind": "build", "status": "running",
        "host_pid": 2 ** 22 + 1,          # the wrapper that owned it is gone
        "pid": os.getpid()}))             # its EDA child is still running
    r = tools.job_status("orph1234")
    assert "orphaned" in r["status"] and str(os.getpid()) in r["status"]


def test_job_status_keeps_running_while_its_process_is_alive(env):
    d = env / "p" / "build" / "jobs"
    d.mkdir(parents=True)
    (d / "live1234.json").write_text(json.dumps({
        "job_id": "live1234", "kind": "build", "status": "running", "host_pid": os.getpid()}))
    r = tools.job_status("live1234")
    assert r["status"] == "running"


def test_timeout_kills_job(env, counter, monkeypatch):
    monkeypatch.setenv("FAKE_SLEEP", "30")
    t = time.time()
    r = tools.build(counter, until="synth", timeout_seconds=1, wait_seconds=20)
    assert r["status"] == "timeout" and r["ok"] is False and "Timed out" in r["error"] and time.time() - t < 15


def test_unknown_job():
    assert tools.job_status("nope")["ok"] is False


# ------------------------------------------------------------- safety checks
def test_write_file_confinement(env, counter):
    for bad in ("../escape.v", "/etc/passwd", "build/x.v", "src/a{b}.v", "src/a$b.v", "", "src/a;b.v"):
        assert tools.write_file(counter, bad, "x")["ok"] is False, bad
    assert not (env / "escape.v").exists()
    assert tools.write_file(counter, "src/sub/ok.v", "module ok; endmodule")["ok"]


def test_symlink_escape_blocked(env, counter):
    (env / "outside").mkdir()
    (env / counter / "src" / "link").symlink_to(env / "outside")
    assert tools.write_file(counter, "src/link/x.v", "x")["ok"] is False
    assert tools.read_file(counter, "src/link/../../../outside")["ok"] is False


def test_project_outside_workspace_rejected(env):
    assert tools.project_init("../elsewhere")["ok"] is False
    assert tools.get_config("/tmp")["ok"] is False


def test_config_validation_blocks_tcl_injection(env, counter):
    for bad in ({"part": "xc7; exec rm -rf /"}, {"top": "a b"}, {"generics": {"W": "1; exit"}},
                {"directives": {"synth": "x] [exec"}}, {"sources": ["../../etc/*"]}, {"sources": ["src/{x}.v"]},
                {"jobs": 0}, {"bogus": 1}, {"defines": {"a b": 1}}):
        r = tools.set_config(counter, bad)
        assert r["ok"] is False, bad
    assert json.loads((env / counter / "fpga.json").read_text())["part"] == "xc7a35ticsg324-1L"


def test_windows_paths_reach_tcl_with_forward_slashes(monkeypatch):
    from kiln import config, scripts

    win = r"C:\Users\me\fpga\demo\src\top.v"
    with pytest.raises(config.ToolError):                      # POSIX: a backslash is never allowed
        config.tcl_safe(win)
    monkeypatch.setattr(config, "_WINDOWS", True)
    assert config.tcl_safe(win) == "C:/Users/me/fpga/demo/src/top.v"
    assert scripts._b(win) == "{C:/Users/me/fpga/demo/src/top.v}"
    for bad in (r"C:\a\{b}.v", r"C:\a\b;c.v", "C:/a/$x.v"):  # injection characters still rejected
        with pytest.raises(config.ToolError):
            config.tcl_safe(bad)


def test_set_config_null_resets_to_default(env, counter):
    tools.set_config(counter, {"jobs": 8})
    assert tools.get_config(counter)["config"]["jobs"] == 8
    tools.set_config(counter, {"jobs": None})
    assert tools.get_config(counter)["config"]["jobs"] == 4


def test_set_config_merges_into_the_asic_object(env, counter):
    """Adding one LibreLane variable must not drop the others: replacing asic wholesale is a silent wipe."""
    tools.set_config(counter, {"asic": {"FP_CORE_UTIL": 30, "SYNTH_ELABORATE_ONLY": True}})
    tools.set_config(counter, {"asic": {"GRT_ANTENNA_REPAIR_JUMPER_ONLY": True}})
    asic = tools.get_config(counter)["config"]["asic"]
    assert asic == {"FP_CORE_UTIL": 30, "SYNTH_ELABORATE_ONLY": True, "GRT_ANTENNA_REPAIR_JUMPER_ONLY": True}
    # a nested value still replaces that entry, and null still clears the whole key
    tools.set_config(counter, {"asic": {"FP_CORE_UTIL": 45}})
    assert tools.get_config(counter)["config"]["asic"]["FP_CORE_UTIL"] == 45
    tools.set_config(counter, {"asic": None})
    assert tools.get_config(counter)["config"]["asic"] == {}


def test_get_config_warnings(env):
    tools.project_init("w")
    w = tools.get_config("w")["warnings"]
    assert any("part" in x for x in w) and any("sources" in x for x in w)


def test_build_requires_part_and_sources(env):
    tools.project_init("n")
    assert "part" in tools.build("n")["error"]
    tools.set_config("n", {"part": "xc7a35ticsg324-1L"})
    assert "No HDL sources" in tools.build("n")["error"]


def test_program_device_requires_confirm_and_bitstream(env, counter):
    assert "confirm" in tools.program_device(counter)["error"]
    assert "bitstream" in tools.program_device(counter, confirm=True)["error"]
    assert tools.program_device(counter, bitstream="../x.bit", confirm=True)["ok"] is False


def test_project_init_refuses_overwrite(env, counter):
    assert tools.project_init(counter)["ok"] is False
    assert tools.project_init(counter, overwrite=True)["ok"]


def test_clean_and_list_files(env, counter):
    tools.build(counter, until="synth")
    names = {f["path"] for f in tools.list_files(counter)["files"]}
    assert "src/top.v" in names and "build/post_synth.dcp" in names
    assert not any(n.startswith("build/scripts") for n in names)
    assert tools.clean(counter)["ok"] and not (env / counter / "build").exists()


def test_vhdl_and_systemverilog_use_right_commands(env):
    tools.project_init("v", part="xc7a35ticsg324-1L", top="t")
    tools.write_file("v", "src/t.sv", "module t; endmodule\n")
    tools.write_file("v", "src/u.vhd", "entity u is end;\n")
    tools.set_config("v", {"vhdl2008": True})
    assert tools.build("v", until="rtl")["ok"]
    log = calls(env, "v")
    assert any(l.startswith("read_verilog -sv") for l in log) and any(l.startswith("read_vhdl -vhdl2008") for l in log)
    assert "-rtl" in next(l for l in log if l.startswith("synth_design"))


def test_include_dir_from_headers(env):
    tools.project_init("h", part="xc7a35ticsg324-1L", top="t")
    tools.write_file("h", "src/inc/defs.vh", "`define X 1\n")
    tools.write_file("h", "src/t.v", "`include \"defs.vh\"\nmodule t; endmodule\n")
    assert tools.build("h", until="rtl")["ok"]
    synth = next(l for l in calls(env, "h") if l.startswith("synth_design"))
    assert "-include_dirs" in synth and "src/inc" in synth


# ------------------------------------------------------------------- CLI/MCP
def test_cli_call_and_tools(env):
    base = [sys.executable, "-m", "kiln"]
    src = str(Path(__file__).parents[1] / "src")
    import os
    e = {**os.environ, "PYTHONPATH": src}
    out = subprocess.run(base + ["call", "project_init", '{"project": "cli", "template": "counter"}'], env=e, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    out = subprocess.run(base + ["call", "build", '{"project": "cli", "until": "synth", "wait_seconds": 0}'], env=e, capture_output=True, text=True)
    assert out.returncode == 0 and json.loads(out.stdout)["status"] == "succeeded"
    assert subprocess.run(base + ["call", "nope"], env=e, capture_output=True, text=True).returncode == 2
    assert "build" in subprocess.run(base + ["tools"], env=e, capture_output=True, text=True).stdout


def test_mcp_server_registers_every_tool():
    import asyncio
    from kiln.server import create_server

    server = create_server()
    listed = asyncio.run(server.list_tools())
    tools_list = getattr(listed, "tools", listed)
    names = {t.name for t in tools_list}
    assert names == set(tools.TOOLS)
    build = next(t for t in tools_list if t.name == "build")
    schema = getattr(build, "input_schema", None) or build.inputSchema
    assert "until" in schema["properties"] and "project" not in schema.get("required", [])


def test_vivado_only_leaves_out_model_tools(monkeypatch):
    import asyncio
    from kiln.server import create_server

    vivado = set(tools.TOOLS) - set(tools.MODEL_TOOLS)
    assert len(vivado) == 21 and set(tools.MODEL_TOOLS) <= set(tools.TOOLS)   # signoff joined the asic tools
    assert set(tools.active_tools(vivado_only=True)) == vivado
    assert set(tools.active_tools()) == set(tools.TOOLS)            # the dev install has the extras

    server = create_server(vivado_only=True)
    listed = asyncio.run(server.list_tools())
    assert {t.name for t in getattr(listed, "tools", listed)} == vivado
    assert "gguf" not in server.instructions and "gguf" in create_server().instructions

    # the optional packages are missing: same result without asking
    real = tools.importlib.util.find_spec
    monkeypatch.setattr(tools.importlib.util, "find_spec", lambda m, *a: None if m == "gguf" else real(m, *a))
    assert set(tools.active_tools()) == vivado


def test_cli_vivado_only(env):
    import os
    e = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    base = [sys.executable, "-m", "kiln"]
    run = lambda *a: subprocess.run(base + list(a), env=e, capture_output=True, text=True)
    assert "gguf_inspect" in run("tools").stdout
    only = run("tools", "--vivado-only").stdout
    assert "build" in only and "gguf_inspect" not in only
    r = run("call", "--vivado-only", "gguf_inspect", '{"model": "x.gguf"}')
    assert r.returncode == 2 and "unknown tool" in r.stdout


def test_old_viviendo_environment_names_still_work(env, monkeypatch):
    from kiln import config
    monkeypatch.delenv("KILN_WORKSPACE")
    monkeypatch.setenv("VIVIENDO_WORKSPACE", str(env / "old"))
    assert config.workspace_root() == (env / "old").resolve()
    monkeypatch.setenv("KILN_WORKSPACE", str(env / "new"))                       # the new name wins
    assert config.workspace_root() == (env / "new").resolve()
