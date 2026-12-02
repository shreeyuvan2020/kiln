"""Generate the Tcl scripts and simulator command lines that Vivado runs.

All flows are Vivado *non-project* mode: plain files in, plain files out, so
the result depends only on what is on disk.  Scripts run with cwd = <project>/build.

Protocol with the log parser: the script prints
    @@STAGE_DONE <stage>   after each completed stage
    @@FATAL <message>      if any command raised a Tcl error
    @@DONE                 as its last line when everything succeeded
"""
from __future__ import annotations

from pathlib import Path

from .config import Project, SourceSet, ToolError, tcl_safe
from .jobs import Step

STAGES = ("rtl", "synth", "impl", "bitstream")

# kind -> (Tcl command with {file} / {n} placeholders, needs implemented design)
REPORTS: dict[str, str] = {
    "utilization": "report_utilization -file {file}",
    "utilization_hier": "report_utilization -hierarchical -file {file}",
    "timing_summary": "report_timing_summary -max_paths {n} -file {file}",
    "timing_paths": "report_timing -max_paths {n} -sort_by slack -delay_type {delay} -file {file}",
    "power": "report_power -file {file}",
    "drc": "report_drc -file {file}",
    "methodology": "report_methodology -file {file}",
    "cdc": "report_cdc -file {file}",
    "clocks": "report_clocks -file {file}",
    "clock_interaction": "report_clock_interaction -file {file}",
    "high_fanout": "report_high_fanout_nets -max_nets {n} -file {file}",
    "control_sets": "report_control_sets -verbose -file {file}",
    "io": "report_io -file {file}",
    "route_status": "report_route_status -file {file}",
}


def _b(path: str | Path) -> str:
    return "{" + tcl_safe(path) + "}"


def _wrap(body: list[str], jobs: int) -> str:
    """Wrap commands so any Tcl error becomes `@@FATAL` + non-zero exit."""
    lines = [
        f"set_param general.maxThreads {jobs}",
        "set vl_rc [catch {",
        *["  " + l for l in body],
        "} vl_err]",
        "if {$vl_rc} {",
        '  puts "@@FATAL $vl_err"',
        "  exit 1",
        "}",
        'puts "@@DONE"',
        "exit 0",
        "",
    ]
    return "\n".join(lines)


def read_sources(p: Project, ss: SourceSet, with_xdc: bool) -> list[str]:
    cmds: list[str] = []
    vhdl_flag = " -vhdl2008" if p.cfg["vhdl2008"] else ""
    for f in ss.by_kind.get("verilog", []):
        cmds.append(f"read_verilog {_b(f)}")
    for f in ss.by_kind.get("systemverilog", []):
        cmds.append(f"read_verilog -sv {_b(f)}")
    for f in ss.by_kind.get("vhdl", []):
        cmds.append(f"read_vhdl{vhdl_flag} {_b(f)}")
    if with_xdc:
        for f in p.constraint_files()[0]:
            cmds.append(f"read_xdc {_b(f)}")
    return cmds


def _synth_cmd(p: Project, ss: SourceSet, rtl: bool) -> str:
    c = p.cfg
    parts = ["synth_design", f"-top {c['top']}", f"-part {c['part']}"]
    if rtl:
        parts.append("-rtl")
    else:
        if c["flatten_hierarchy"]:
            parts.append(f"-flatten_hierarchy {c['flatten_hierarchy']}")
        if c["directives"].get("synth"):
            parts.append(f"-directive {c['directives']['synth']}")
    if c["out_of_context"]:
        parts.append("-mode out_of_context")
    for k, v in c["generics"].items():
        parts.append(f"-generic {k}={v}")
    for k, v in c["defines"].items():
        parts.append(f"-verilog_define {k}={v}")
    if ss.include_dirs:
        parts.append("-include_dirs [list " + " ".join(_b(d) for d in ss.include_dirs) + "]")
    return " ".join(parts)


def build_tcl(p: Project, ss: SourceSet, until: str) -> str:
    c = p.cfg
    if until not in STAGES:
        raise ToolError(f"until must be one of {list(STAGES)}")
    if not c["part"]:
        raise ToolError('Set "part" in fpga.json first (e.g. "xc7a35ticsg324-1L"); use list_parts to search.')
    if not ss:
        raise ToolError(f"No HDL sources matched {c['sources']}. Write files with write_file or fix 'sources' in fpga.json.")
    if until == "bitstream" and c["out_of_context"]:
        raise ToolError("out_of_context designs have no I/O and cannot produce a bitstream. Set out_of_context=false and constrain pins.")
    d = c["directives"]
    flag = lambda stage: f" -directive {d[stage]}" if d.get(stage) else ""

    b = ["file mkdir reports"]
    b += read_sources(p, ss, with_xdc=(until != "rtl"))
    if until == "rtl":
        b += [_synth_cmd(p, ss, rtl=True), "puts \"@@STAGE_DONE rtl\""]
        return _wrap(b, c["jobs"])

    b += [
        _synth_cmd(p, ss, rtl=False),
        "write_checkpoint -force post_synth.dcp",
        "report_utilization -file reports/synth_utilization.rpt",
        "report_timing_summary -max_paths 10 -file reports/synth_timing_summary.rpt",
        'puts "@@STAGE_DONE synth"',
    ]
    if until in ("impl", "bitstream"):
        b += [f"opt_design{flag('opt')}", f"place_design{flag('place')}"]
        if c["phys_opt"]:
            b.append(f"phys_opt_design{flag('phys_opt')}")
        b += [
            f"route_design{flag('route')}",
            "write_checkpoint -force post_route.dcp",
            "report_utilization -file reports/route_utilization.rpt",
            "report_timing_summary -max_paths 10 -file reports/route_timing_summary.rpt",
            "report_power -file reports/route_power.rpt",
            "report_drc -file reports/route_drc.rpt",
            "report_route_status -file reports/route_status.rpt",
            'puts "@@STAGE_DONE impl"',
        ]
    if until == "bitstream":
        b += [f"write_bitstream -force {c['top']}.bit", 'puts "@@STAGE_DONE bitstream"']
    return _wrap(b, c["jobs"])


def report_tcl(p: Project, dcp: Path, kind: str, out: Path, n: int, delay: str) -> str:
    if kind not in REPORTS:
        raise ToolError(f"Unknown report kind {kind!r}. Choose from {sorted(REPORTS)}")
    if delay not in ("max", "min", "min_max"):
        raise ToolError("delay_type must be max, min or min_max")
    cmd = REPORTS[kind].format(file=_b(out), n=int(n), delay=delay)
    return _wrap([f"open_checkpoint {_b(dcp)}", cmd, 'puts "@@STAGE_DONE report"'], p.cfg["jobs"])


def adhoc_wrapper(p: Project, user_script: Path, checkpoint: Path | None) -> str:
    b = []
    if checkpoint:
        b.append(f"open_checkpoint {_b(checkpoint)}")
    b.append(f"source {_b(user_script)}")
    return _wrap(b, p.cfg["jobs"])


def parts_tcl(pattern: str) -> str:
    return _wrap([f"puts \"@@PARTS_BEGIN\"", f"foreach p [get_parts {pattern}] {{ puts \"@@PART $p\" }}", 'puts "@@PARTS_END"'], 4)


def program_tcl(bit: Path, device_index: int) -> str:
    return _wrap(
        [
            "open_hw_manager",
            "connect_hw_server",
            "open_hw_target",
            f"set vl_dev [lindex [get_hw_devices] {int(device_index)}]",
            "current_hw_device $vl_dev",
            f"set_property PROGRAM.FILE {_b(bit)} $vl_dev",
            "program_hw_devices $vl_dev",
            "refresh_hw_device $vl_dev",
            'puts "@@STAGE_DONE program"',
            "close_hw_target",
            "disconnect_hw_server",
            "close_hw_manager",
        ],
        4,
    )


# ---------------------------------------------------------------- simulation
def compile_steps(p: Project, ss: SourceSet, tool, cwd: Path) -> list[Step]:
    """xvlog / xvhdl invocations that compile `ss` (also used on its own as a fast syntax check)."""
    c = p.cfg
    steps: list[Step] = []
    inc = [a for d in ss.include_dirs for a in ("-i", str(d))]
    defs = [a for k, v in c["defines"].items() for a in ("-d", f"{k}={v}")]
    kinds = ss.by_kind
    if kinds.get("verilog"):
        steps.append(Step("xvlog", [str(tool("xvlog")), "--incr", *defs, *inc, *map(str, kinds["verilog"])], cwd))
    if kinds.get("systemverilog"):
        steps.append(Step("xvlog-sv", [str(tool("xvlog")), "--incr", "-sv", *defs, *inc, *map(str, kinds["systemverilog"])], cwd))
    if kinds.get("vhdl"):
        v = ["-2008"] if c["vhdl2008"] else []
        steps.append(Step("xvhdl", [str(tool("xvhdl")), "--incr", *v, *map(str, kinds["vhdl"])], cwd))
    return steps


def sim_steps(p: Project, ss: SourceSet, sim_top: str, run_for: str | None, tool, install_root: Path, sim_dir: Path):
    """Return ([Step], xsim_batch_text) for xvlog/xvhdl -> xelab -> xsim."""
    c = p.cfg
    steps = compile_steps(p, ss, tool, sim_dir)
    units = [f"work.{sim_top}"]
    libs: list[str] = []
    if c["sim_unisim"]:
        glbl = install_root / "data" / "verilog" / "src" / "glbl.v"
        steps.append(Step("xvlog-glbl", [str(tool("xvlog")), "--incr", str(glbl)], sim_dir))
        units.append("work.glbl")
        libs = ["-L", "unisims_ver", "-L", "unimacro_ver", "-L", "secureip"]
    gen = [a for k, v in c["generics"].items() for a in ("-generic_top", f"{k}={v}")]
    # --timescale: modules without `timescale get 1ns/1ps instead of failing elaboration
    # (XSIM 43-4099) when another module, typically the testbench, declares one.
    steps.append(Step("xelab", [str(tool("xelab")), "-debug", "typical", "--timescale", "1ns/1ps", "-s", "vl_snap",
                                *libs, *gen, *units], sim_dir))
    run = f"run {run_for}" if run_for else "run all"
    batch = f"{run}\nquit\n"
    steps.append(Step("xsim", [str(tool("xsim")), "vl_snap", "-tclbatch", "vl_run.tcl"], sim_dir))
    return steps, batch
