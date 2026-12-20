"""The tools an LLM agent calls.  Each is a plain function returning a JSON-able dict.

`server.py` exposes them over MCP and `__main__.py` over a CLI, so the logic lives
only here.  Failures the caller can fix come back as {"ok": false, "error": ...}.

Long-running work (synthesis, implementation, simulation) runs as a background job:
the tool waits `wait_seconds` and returns the finished result, or
{"status": "running", "job_id": ...} to be polled with `job_status`.
"""
import functools
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from . import asic, jobs, oss, parse, scripts, vivado
from . import shuttle as slots
from .config import (
    BUILD_DIR, CONFIG_NAME, DEFAULTS, IDENT, SIM_TIME, TOOLCHAINS, Project, ToolError, inside,
    env, resolve_project_dir, tcl_safe, validate, workspace_root,
)
from .jobs import MANAGER, Job, Step, new_id

TOOLS: dict[str, Callable] = {}
# The GGUF / test-vector tools need the optional `models` extra (gguf, numpy); the rest only need Vivado.
MODEL_TOOLS = ("gguf_inspect", "make_test_vectors", "make_model_vectors", "compare_vectors")
DEFAULT_WAIT = 45
MAX_FILE_BYTES = 1_000_000
PASS_RE = r"\bPASS(ED)?\b"
FAIL_RE = r"\bFAIL(ED)?\b|\bERROR\b|\bFatal\b|Assertion violation"
KEY_RESOURCES = {
    "Slice LUTs", "Slice Registers", "CLB LUTs", "CLB Registers", "LUT as Logic",
    "Block RAM Tile", "URAM", "DSPs", "Bonded IOB",
}


def active_tools(vivado_only: bool = False) -> dict[str, Callable]:
    """The tools to expose: all of them, or only the Vivado ones when `vivado_only` is set or the
    `models` extra (gguf, numpy) is not installed."""
    if vivado_only or any(importlib.util.find_spec(m) is None for m in ("gguf", "numpy")):
        return {k: v for k, v in TOOLS.items() if k not in MODEL_TOOLS}
    return dict(TOOLS)


def tool(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ToolError as e:
            return {"ok": False, "error": str(e)}

    TOOLS[fn.__name__] = wrapper
    return wrapper


# ------------------------------------------------------------------ helpers
def _file_in_project(p_root: Path, rel: str, allow_build: bool) -> Path:
    if not rel or Path(rel).is_absolute() or "\x00" in rel:
        raise ToolError(f"path {rel!r} must be a non-empty path relative to the project.")
    target = (p_root / rel).resolve()
    if not inside(target, p_root):
        raise ToolError(f"path {rel!r} escapes the project directory.")
    if not allow_build and inside(target, p_root / BUILD_DIR):
        raise ToolError(f"{BUILD_DIR}/ holds generated output; write sources elsewhere (e.g. src/).")
    return target


def _write_script(p: Project, name: str, text: str) -> Path:
    d = p.build / "scripts"
    d.mkdir(parents=True, exist_ok=True)
    f = d / name
    f.write_text(text)
    tcl_safe(f)
    return f


def _base(p: Project, job: Job, require_marker: bool) -> tuple[str, dict[str, Any]]:
    text = job.log_path.read_text(errors="replace") if job.log_path.exists() else ""
    tc = p.cfg["toolchain"]
    if tc == "vivado":
        msgs = parse.parse_messages(text, p.root)
    elif tc == "asic":
        msgs = asic.parse_messages(text + "\n" + asic.run_logs(p), p.root)
    else:
        msgs = oss.parse_messages(text, p.root)
    completed = job.status == "succeeded" and (not require_marker or "@@DONE" in text)
    if tc == "asic" and job.status == "failed" and asic.timing_failed_only(text) and (asic.run_dir(p) / "final").is_dir():
        completed = True      # LibreLane exits 2 after a complete run whose only complaint is setup / hold violations
        job.status = "succeeded"
    ok = completed and not msgs["counts"]["errors"]
    res: dict[str, Any] = {
        "ok": ok, "job_id": job.id, "status": job.status,
        "elapsed_seconds": job.elapsed, "log": p.rel(job.log_path), "messages": msgs,
    }
    if job.status == "timeout":
        res["error"] = "Timed out and was killed. Raise timeout_seconds or simplify the design."
        if tc == "asic":
            res["error"] += (" A sky130A flow to bitstream usually needs several hours (synthesis alone is minutes at "
                             "100k+ cells): pass timeout_seconds=28800, and build(until=..., resume=true) to continue "
                             "from the last completed step instead of starting over.")
    elif job.status == "succeeded" and not completed:
        res["error"] = "The tool exited without reporting completion; see log_tail."
    if not ok:
        res["log_tail"] = parse.tail(text, 40)
    return text, res


def _running(job: Job) -> dict[str, Any]:
    text = job.log_path.read_text(errors="replace") if job.log_path.exists() else ""
    steps = re.findall(r"^@@STEP (\S+)", text, re.M)
    return {
        "ok": True, "status": "running", "job_id": job.id, "kind": job.kind,
        "elapsed_seconds": job.elapsed, "stages_completed": parse.stages_done(text),
        "current_step": steps[-1] if steps else None, "log_tail": parse.tail(text, 8),
        "hint": "Still running. Call job_status(job_id, wait_seconds=...) to wait for it.",
    }


def _await(job: Job, wait: float) -> dict[str, Any]:
    job.done.wait(max(0.0, min(float(wait), 600.0)))
    return job.result if job.done.is_set() and job.result is not None else _running(job)


def _launch(p: Project, kind: str, steps: list[Step], finalize: Callable[[Job], dict], timeout: float, wait: float) -> dict:
    jid = new_id()
    job = Job(
        id=jid, kind=kind, project_root=p.root, steps=steps, timeout=float(timeout),
        log_path=p.build / "logs" / f"{kind}-{jid}.log", finalize=finalize,
    )
    try:
        MANAGER.start(job)
    except RuntimeError as busy:
        raise ToolError(f"Job {busy} is already running for this project. Poll job_status or cancel_job first.")
    return _await(job, wait)


def _results(p: Project) -> dict[str, Any]:
    """Headline numbers from whatever reports the last build produced."""
    out: dict[str, Any] = {}
    for stage in ("synth", "route"):
        f = p.reports / f"{stage}_utilization.rpt"
        if f.is_file():
            util = parse.parse_utilization(f.read_text(errors="replace"))
            out[f"{stage}_utilization"] = {k: v for k, v in util.items() if k in KEY_RESOURCES}
    for stage in ("route", "synth"):
        f = p.reports / f"{stage}_timing_summary.rpt"
        if f.is_file():
            out["timing"] = {"stage": stage, **parse.parse_timing_summary(f.read_text(errors="replace"))}
            break
    f = p.reports / "route_power.rpt"
    if f.is_file():
        out["power"] = parse.parse_power(f.read_text(errors="replace"))
    return out


def _clear_outputs(p: Project) -> None:
    shutil.rmtree(p.reports, ignore_errors=True)
    for pat in ("*.dcp", "*.bit", "*.bin", "*.fs", "*.config", "*.asc", "*.json"):
        for f in p.build.glob(pat):
            f.unlink()


# --------------------------------------------------------------- environment
def _toolchain(name: str) -> str:
    if name not in TOOLCHAINS:
        raise ToolError(f"toolchain must be one of {list(TOOLCHAINS)}")
    return name


@tool
def environment_info(toolchain: str = "vivado") -> dict:
    """Report whether the toolchain is installed and usable, its version, and the workspace directory.

    `toolchain`: 'vivado' (AMD, default), or an open-source flow: 'ecp5' (Lattice ECP5), 'ice40' (Lattice
    iCE40), 'gowin' (Gowin); these need yosys, nextpnr, a bitstream packer, iverilog, and openFPGALoader to
    program. 'asic' is LibreLane, RTL to GDSII on the sky130A or gf180mcuD PDK (found through LIBRELANE_DIR or PATH).
    Call this first. If tools are missing, tell the user how to install them (the result says how).
    """
    info: dict[str, Any] = {"ok": True, "workspace": str(workspace_root()), "running_jobs": [
        {"job_id": j.id, "kind": j.kind} for j in MANAGER._jobs.values() if not j.done.is_set()
    ]}
    if _toolchain(toolchain) == "asic":
        try:
            prefix = asic._prefix()
        except ToolError as e:
            return {**info, "toolchain": "asic", "tools_found": False, "problem": str(e)}
        ver = asic.version()
        pdks = {k: asic.pdk_installed(k) for k in asic.PDKS}
        info.update(toolchain="asic", tools_found=ver is not None, librelane=ver, environment=next((x for x in prefix if x.endswith("shell.nix")), "PATH"),
                    pdks=pdks)
        if ver is None:
            info["problem"] = f"`librelane --version` failed in {info['environment']}. {asic.INSTALL_HINT}"
        elif not all(pdks.values()):
            info["note"] = (f"The PDK of {[k for k, v in pdks.items() if not v]} is not installed yet: the first build with "
                            "it downloads it (sky130A about 2 GB, gf180mcuD about 4 GB).")
        return info
    if toolchain != "vivado":
        f = oss.family(toolchain)
        needed = oss.required_tools(f)
        tools = {t: {"path": shutil.which(t), "version": oss.version(t)} for t in (*needed, *oss.OPTIONAL_TOOLS)}
        missing = [t for t in needed if not tools[t]["path"]]
        info.update(toolchain=toolchain, tools_found=not missing, tools=tools)
        if missing:
            info["problem"] = f"Missing {missing}. {oss.install_hint(toolchain)}"
        elif not tools["openFPGALoader"]["path"]:
            info["note"] = "openFPGALoader is not installed: building works, program_device does not."
        return info
    try:
        exe = vivado.find_vivado()
    except ToolError as e:
        return {**info, "vivado_found": False, "problem": str(e)}
    info.update(vivado_found=True, vivado=str(exe))
    try:
        r = subprocess.run([str(exe), "-version"], capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        info["version"] = (r.stdout.strip().splitlines() or [""])[0]
    except (OSError, subprocess.TimeoutExpired) as e:
        info["version_error"] = repr(e)
    return info


@tool
def list_parts(pattern: str = "xc7a35t*", limit: int = 50, toolchain: str = "vivado") -> dict:
    """Search Vivado's device list. `pattern` is a glob such as 'xc7a*csg324*' or 'xczu*'.

    The part names returned go into fpga.json's "part" field (e.g. xc7a35ticsg324-1L).
    Starts Vivado, so it takes several seconds. With an open-source toolchain ('ecp5', 'ice40', 'gowin'),
    `pattern` and `limit` are ignored and the part-name format, devices and examples are listed
    (for 'asic' the part is the PDK: "sky130A" or "gf180mcuD").
    """
    if _toolchain(toolchain) == "asic":
        return {"ok": True, **asic.devices(), "shuttles": slots.describe()}
    if toolchain != "vivado":
        return {"ok": True, **oss.devices(toolchain)}
    if not re.fullmatch(r"[A-Za-z0-9_\-*?]+", pattern):
        raise ToolError("pattern may only contain letters, digits, _ - * ?")
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "parts.tcl"
        script.write_text(scripts.parts_tcl(pattern))
        try:
            r = subprocess.run(vivado.vivado_argv(script), cwd=d, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ToolError("Vivado did not answer within 300 s.")
    parts = re.findall(r"^@@PART (\S+)", r.stdout, re.M)
    if r.returncode != 0 and not parts:
        raise ToolError("Vivado failed: " + " | ".join(parse.tail(r.stdout, 5)))
    return {"ok": True, "count": len(parts), "parts": parts[:limit], "truncated": len(parts) > limit}


# ------------------------------------------------------------ project / files
_TEMPLATE_TOP = """module top #(parameter WIDTH = 8) (
    input  wire             clk,
    input  wire             rst,
    input  wire             en,
    output reg  [WIDTH-1:0] count
);
    always @(posedge clk) begin
        if (rst)     count <= {WIDTH{1'b0}};
        else if (en) count <= count + 1'b1;
    end
endmodule
"""
_TEMPLATE_TB = """`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, en = 0;
    wire [7:0] count;
    integer errors = 0;
    top dut (.clk(clk), .rst(rst), .en(en), .count(count));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(posedge clk);
        rst <= 0; en <= 1;
        repeat (10) @(posedge clk);
        @(negedge clk);
        if (count !== 8'd10) begin
            $display("FAIL: count=%0d, expected 10", count);
            errors = errors + 1;
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
"""
_TEMPLATE_XDC = "create_clock -period 10.000 -name clk [get_ports clk]\n"
_TEMPLATE_LPF = 'FREQUENCY PORT "clk" 100 MHZ;\n'  # no LOCATE lines: nextpnr places the pins itself


@tool
def project_init(project: str, part: str = "", top: str = "top", template: str = "empty", overwrite: bool = False,
                 toolchain: str = "vivado") -> dict:
    """Create a project directory with fpga.json and src/, tb/, constraints/ folders.

    `project` is a directory path relative to the workspace. `template`: 'empty', or 'counter'
    (a working 8-bit counter + self-checking testbench + clock constraint, synthesised
    out-of-context so it needs no pin assignments; good for checking the toolchain).
    `toolchain`: 'vivado' (AMD, default), or 'ecp5' / 'ice40' / 'gowin' (open source: yosys + nextpnr;
    parts like "25k-CABGA256-6", "up5k-sg48", "GW1N-9C:GW1NR-LV9QN88PC6/I5"; constraints in .lpf / .pcf /
    .cst). The counter template then leaves its pins to nextpnr and targets 100 MHz. 'asic' (LibreLane, part
    "sky130A" or "gf180mcuD"): the counter template targets 100 MHz (50 on gf180mcuD) and sets FP_CORE_UTIL 30 (the default 50 leaves a design
    this small too little room to place).
    """
    open_source = _toolchain(toolchain) != "vivado"
    if template not in ("empty", "counter"):
        raise ToolError("template must be 'empty' or 'counter'")
    root = resolve_project_dir(project)
    cfg_path = root / CONFIG_NAME
    if cfg_path.exists() and not overwrite:
        raise ToolError(f"{cfg_path} already exists. Use set_config to change it, or overwrite=true.")
    name = re.sub(r"[^A-Za-z0-9_]", "_", root.name) or "design"
    if not IDENT.match(name):
        name = "d_" + name
    example = {"vivado": "xc7a35ticsg324-1L", "asic": "sky130A"}.get(toolchain) or (oss.family(toolchain).examples[0] if open_source else "")
    default_part = example if template == "counter" else ""
    cfg: dict[str, Any] = {"name": name, "part": part or default_part, "top": top}
    if open_source:
        cfg["toolchain"] = toolchain
    if template == "counter":
        cfg.update(top="top")
        if not open_source:
            cfg.update(out_of_context=True)
        elif toolchain == "asic":
            cfg.update(clock_mhz=asic.PDKS.get(cfg["part"], asic.PDKS["sky130A"]).clock_mhz, asic={"FP_CORE_UTIL": 30})
        elif not oss.family(toolchain).clock_in_constraints:
            cfg.update(clock_mhz=100)          # no clock constraint in this format: nextpnr gets --freq
    validate({**DEFAULTS, **cfg})
    for d in ("src", "tb", "constraints"):
        (root / d).mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    files = [CONFIG_NAME]
    if template == "counter":
        files_to_write = [("src/top.v", _TEMPLATE_TOP), ("tb/tb.v", _TEMPLATE_TB)]
        if not open_source:
            files_to_write.append(("constraints/clock.xdc", _TEMPLATE_XDC))
        elif toolchain == "ecp5":
            files_to_write.append(("constraints/clock.lpf", _TEMPLATE_LPF))   # asic: clock_mhz is enough, no .sdc
        for rel, text in files_to_write:
            (root / rel).write_text(text)
            files.append(rel)
    return {"ok": True, "project": str(root), "files": files, "next": "write_file the HDL into src/, tb/, constraints/, then check_syntax / simulate / build."}


@tool
def get_config(project: str = "") -> dict:
    """Return the effective fpga.json (defaults filled in) and the files its globs currently match."""
    p = Project.load(project)
    ss = p.design_files()
    cons, _ = p.constraint_files()
    tb, _ = p.expand(p.cfg["sim_sources"])
    warnings = []
    if not p.cfg["part"]:
        warnings.append("'part' is empty: set it (see list_parts) before synthesis.")
    if not ss:
        warnings.append("No design sources match 'sources'.")
    if not tb:
        warnings.append("No testbench files match 'sim_sources'.")
    if not cons and not p.cfg["out_of_context"] and p.cfg["toolchain"] != "asic":
        ext = ".xdc" if p.cfg["toolchain"] == "vivado" else oss.fam(p).constraints
        warnings.append(f"No {ext} constraints: pins and clocks are unconstrained, so a bitstream will not be usable.")
    return {
        "ok": True, "config": p.cfg, "warnings": warnings,
        "design_sources": [p.rel(f) for f in ss.ordered],
        "testbench_sources": [p.rel(f) for f in tb],
        "constraints": [p.rel(f) for f in cons],
        "include_dirs": [p.rel(d) for d in ss.include_dirs],
    }


@tool
def set_config(project: str, updates: dict[str, Any]) -> dict:
    """Merge `updates` into fpga.json (validated). A value of null resets that key to its default.

    Keys: name, toolchain (vivado | ecp5 | ice40 | gowin | asic), part, clock_mhz (open-source flows), top, sources, constraints, include_dirs, sim_sources, sim_top, vhdl2008,
    generics, defines, out_of_context, directives {synth,opt,place,phys_opt,route}, phys_opt,
    flatten_hierarchy, jobs, sim_unisim, asic (LibreLane variables, e.g. {"FP_CORE_UTIL": 30}), macros (asic: SRAM macros, see list_parts).
    The dict-valued keys (asic, directives, generics, defines, macros) merge into what is there, so adding one
    LibreLane variable or one macro keeps the rest; a nested value replaces that entry, and null clears the whole key.
    """
    root = resolve_project_dir(project)
    Project.load(project)  # also checks the existing file is sane
    cfg_path = root / CONFIG_NAME
    raw = json.loads(cfg_path.read_text())
    for k, v in updates.items():
        if v is None:
            raw.pop(k, None)
        elif isinstance(v, dict) and isinstance(raw.get(k), dict) and isinstance(DEFAULTS.get(k), dict):
            raw[k] = {**raw[k], **v}          # add the key without dropping the ones already set
        else:
            raw[k] = v
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise ToolError(f"Unknown keys {unknown}. Valid keys: {sorted(DEFAULTS)}")
    validate({**DEFAULTS, **raw})
    cfg_path.write_text(json.dumps(raw, indent=2) + "\n")
    return {"ok": True, "config": {**DEFAULTS, **raw}}


@tool
def write_file(project: str, path: str, content: str) -> dict:
    """Create or overwrite a file (HDL, .xdc, memory init, ...) at `path` relative to the project.

    Not allowed inside build/. Typical locations: src/*.v|sv|vhd, tb/*, constraints/*.xdc.
    """
    p_root = resolve_project_dir(project)
    if len(content.encode()) > MAX_FILE_BYTES:
        raise ToolError(f"File larger than {MAX_FILE_BYTES} bytes.")
    target = _file_in_project(p_root, path, allow_build=False)
    tcl_safe(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return {"ok": True, "path": str(target.relative_to(p_root)), "bytes": len(content.encode())}


@tool
def read_file(project: str, path: str, max_chars: int = 20000) -> dict:
    """Read a text file in the project, including build/reports/* and build/logs/*."""
    p_root = resolve_project_dir(project)
    target = _file_in_project(p_root, path, allow_build=True)
    if not target.is_file():
        raise ToolError(f"{path} does not exist.")
    data = target.read_bytes()
    if b"\x00" in data[:4096]:
        raise ToolError(f"{path} is a binary file.")
    text, truncated = parse.clip(data.decode(errors="replace"), max_chars)
    return {"ok": True, "path": path, "content": text, "truncated": truncated}


@tool
def list_files(project: str = "", limit: int = 200) -> dict:
    """List the files in the project (generated build output is summarised, not listed)."""
    root = resolve_project_dir(project)
    if not root.is_dir():
        raise ToolError(f"{root} does not exist.")
    files = []
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if not f.is_file() or inside(f, root / BUILD_DIR) and rel.parts[1:2] not in (("reports",), ("logs",)) and f.suffix not in (".bit", ".dcp"):
            continue
        if any(part in ("xsim.dir", ".Xil", ".git") for part in rel.parts):
            continue
        files.append({"path": str(rel), "bytes": f.stat().st_size})
    return {"ok": True, "files": files[:limit], "truncated": len(files) > limit}


@tool
def clean(project: str = "") -> dict:
    """Delete the project's build/ directory (checkpoints, reports, logs, bitstream). Sources are untouched."""
    p = Project.load(project)
    if MANAGER.running_for(p.root):
        raise ToolError("A job is running for this project; cancel_job it first.")
    shutil.rmtree(p.build, ignore_errors=True)
    return {"ok": True}


# ------------------------------------------------------------- checks & flows
@tool
def check_syntax(project: str = "", include_testbench: bool = False, wait_seconds: float = DEFAULT_WAIT) -> dict:
    """Fast compile-only check of the HDL with xvlog/xvhdl, or iverilog for the open-source toolchains (seconds). Errors include file and line.

    Catches syntax and many semantic errors but not elaboration problems such as unresolved
    modules or port mismatches; `build(until='rtl')` elaborates the whole design.
    """
    p = Project.load(project)
    ss = p.sim_files() if include_testbench else p.design_files()
    if not ss:
        raise ToolError("No HDL sources matched. Write files with write_file or fix 'sources' in fpga.json.")
    lint = p.build / "lint"
    shutil.rmtree(lint, ignore_errors=True)
    lint.mkdir(parents=True)
    if p.cfg["toolchain"] == "asic":
        steps = asic.wrap(oss.compile_steps(p, ss, lint, asic.exe, asic.sim_models(p)))
    elif p.cfg["toolchain"] != "vivado":
        steps = oss.compile_steps(p, ss, lint)
    else:
        steps = scripts.compile_steps(p, ss, vivado.find_tool, lint)

    def finalize(job: Job) -> dict:
        _, res = _base(p, job, require_marker=False)
        res["files_checked"] = [p.rel(f) for f in ss.ordered]
        return res

    return _launch(p, "lint", steps, finalize, 300, wait_seconds)


@tool
def simulate(
    project: str = "", top: str = "", run_for: str = "", pass_regex: str = PASS_RE, fail_regex: str = FAIL_RE,
    timeout_seconds: float = 600, wait_seconds: float = DEFAULT_WAIT, gate_level: str = "",
    sdf_corner: str = "", dut_path: str = "",
) -> dict:
    """Compile, elaborate and run a testbench in the Vivado simulator (xsim) in batch mode, or in Icarus
    Verilog (iverilog + vvp) with an open-source toolchain.

    The testbench must print something matching `pass_regex` (default: PASS / PASSED) when it
    succeeds and something matching `fail_regex` (default: FAIL, ERROR, Fatal, assertion
    violations) when it does not, and should call $finish. `verdict` is pass | fail | no_verdict.
    `run_for` like '10 us' limits simulated time (default: run until the testbench finishes).
    Set sim_unisim=true in fpga.json when simulating Xilinx primitives.

    asic toolchain: `gate_level` simulates the routed netlist of the last build(until='impl' or 'bitstream') with the
    standard cell models and the same testbench: 'functional' (zero delay) or 'timing' (the SDF of `sdf_corner`, default
    the PDK's nom_tt corner, e.g. nom_tt_025C_1v80 for sky130A, annotated onto the DUT, found in the testbench as `<top> <instance>(...)` or given as `dut_path`
    such as 'tb.dut'; Icarus applies the delays but not the setup / hold checks, so use STA for those).
    """
    p = Project.load(project)
    top = top or p.cfg["sim_top"]
    if not IDENT.match(top):
        raise ToolError("top must be a module name")
    if run_for and not SIM_TIME.match(run_for):
        raise ToolError("run_for must look like '500 ns' (units fs ps ns us ms s)")
    for rx in (pass_regex, fail_regex):
        try:
            re.compile(rx)
        except re.error as e:
            raise ToolError(f"invalid regex {rx!r}: {e}")
    if not p.expand(p.cfg["sim_sources"])[0]:
        raise ToolError(f"No testbench files match {p.cfg['sim_sources']}. Write one into tb/ (write_file).")
    ss = p.sim_files()
    sim_dir = p.build / "sim"
    shutil.rmtree(sim_dir, ignore_errors=True)
    sim_dir.mkdir(parents=True)
    (sim_dir / "dump").mkdir()      # where compare_vectors looks; $fopen cannot create it
    ecp = p.cfg["toolchain"] != "vivado"
    if gate_level and p.cfg["toolchain"] != "asic":
        raise ToolError("gate_level is for the asic toolchain.")
    if ecp:
        if run_for:
            raise ToolError(f"run_for is not supported with toolchain {p.cfg['toolchain']}: end the run in the testbench with $finish.")
        if gate_level:
            steps = asic.gate_sim_steps(p, ss, top, sim_dir, gate_level, sdf_corner, dut_path)
        elif p.cfg["toolchain"] == "asic":      # RTL simulation, with the iverilog of LibreLane's environment
            steps = asic.wrap(oss.sim_steps(p, ss, top, sim_dir, asic.exe, asic.sim_models(p)))
        else:
            steps = oss.sim_steps(p, ss, top, sim_dir)
    else:
        steps, batch = scripts.sim_steps(p, ss, top, run_for or None, vivado.find_tool, vivado.install_root(), sim_dir)
        (sim_dir / "vl_run.tcl").write_text(batch)
    marker = "vvp" if ecp else "xsim"

    def finalize(job: Job) -> dict:
        text, res = _base(p, job, require_marker=False)
        sim = parse.parse_sim(text, pass_regex, fail_regex, marker)
        res.update(sim)
        res["ok"] = res["ok"] and sim["verdict"] == "pass"
        res["output_tail"] = parse.tail(text.rsplit(f"@@STEP {marker}", 1)[-1], 30)
        if "cannot find crt1.o" in text:
            res["hint"] = ("xelab could not link the simulation: Vivado's bundled gcc does not find the C runtime. "
                           "Ask the user to install libc6-dev and start the server with "
                           "LIBRARY_PATH=/usr/lib/x86_64-linux-gnu (Debian/Ubuntu).")
        return res

    return _launch(p, "sim", steps, finalize, timeout_seconds, wait_seconds)


@tool
def build(project: str = "", until: str = "bitstream", timeout_seconds: float = 3600, wait_seconds: float = DEFAULT_WAIT,
          resume: bool = False, from_step: str = "") -> dict:
    """Run the flow up to a stage: 'rtl' (elaborate only, fast), 'synth', 'cts', 'impl' (place & route), 'bitstream'.

    Vivado, or yosys + nextpnr + the packer with an open-source toolchain. With 'asic' (LibreLane): 'rtl' =
    lint, 'synth' = Yosys, 'cts' = clock tree and the post-CTS timing report (catch a clock that is too fast
    before routing and signoff spend the time), 'impl' = place, route and timing analysis on all corners,
    'bitstream' = the whole flow
    (DRC, LVS, antenna: signed-off GDSII in build/librelane/runs/run/final/, with a layout image in render/; with SRAM
    `macros` the flow ends at KLayout's GDS and render, and DRC / LVS are not run);
    its results are area, timing (wns_ns setup, whs_ns hold, per corner), power and signoff. Returns errors/warnings with
    file:line, resource utilisation, timing (wns, timing_met) and, for Vivado, power. Implementation
    can take many minutes: if status is 'running', poll job_status(job_id, wait_seconds=...); the CLI itself
    blocks for the whole timeout_seconds, so wait_seconds only bounds one tool call.
    Timing is only analysed if the constraints define clocks (create_clock in .xdc; FREQUENCY in .lpf; clock_mhz;
    asic: clock_mhz or an .sdc).

    With `resume` an interrupted ASIC run continues from the step that did not finish instead of restarting
    from RTL: build/librelane/runs/run is kept, and `--from` names that step. `from_step` names it yourself,
    which is how one step of a finished run is re-run with a changed setting — detailed routing with a higher
    DRT_ANTENNA_REPAIR_ITERS, say — without paying for the whole flow again. That deletes the steps after it and
    `final/`, because LibreLane numbers a re-run after the old steps: keeping them would double the disk and let
    the old run's reports answer for the new one. A sky130A flow to bitstream
    can take hours (synthesis alone is minutes at 100k+ cells), so raise timeout_seconds for it, and resume
    after a kill rather than paying for the same steps twice. When a run times out, `results` describes the
    steps that did finish and is marked `partial: true` with the stages still missing, because a partial run
    can carry signoff numbers from a flow that never reached DRC and LVS.
    """
    p = Project.load(project)
    ecp = p.cfg["toolchain"] != "vivado"
    is_asic = p.cfg["toolchain"] == "asic"
    if is_asic:
        steps = asic.build_steps(p, p.design_files(), until, p.constraint_files()[0], resume=resume, from_step=from_step)
        if not resume and not from_step:
            _clear_outputs(p)
    elif ecp:
        ss = p.design_files()
        steps = oss.build_steps(p, ss, until, p.build / "scripts" / f"build_{until}.ys")
        text = oss.yosys_script(p, ss, until)
        _clear_outputs(p)
        p.reports.mkdir(parents=True, exist_ok=True)
        _write_script(p, f"build_{until}.ys", text)
    else:
        tcl = scripts.build_tcl(p, p.design_files(), until)
        _clear_outputs(p)
        script = _write_script(p, f"build_{until}.tcl", tcl)
        steps = [Step("vivado", vivado.vivado_argv(script), p.build)]

    def finalize(job: Job) -> dict:
        text, res = _base(p, job, require_marker=not ecp)
        if is_asic:
            res["stages_completed"] = asic.stages_completed(p)
            res["results"] = asic.results(p, until=until)
            if job.status == "timeout":
                # The reports on disk belong to the steps that finished, which may stop before DRC / LVS.
                res["partial"] = True
                res["missing_stages"] = [s for s in ([until] if until not in res["stages_completed"] else [])]
                res["results"]["partial"] = True
                res["hint"] = ("Timed out mid-flow: the numbers above are from the steps that finished, not a "
                               "signed-off run. Call build(until=..., resume=true) to continue from the last "
                               "completed step, and raise timeout_seconds for the remaining work.")
            if res["ok"] and until not in res["stages_completed"]:   # exit 0 but the run never reached the stage asked for
                res["ok"] = False
                res["error"] = f"LibreLane exited without completing stage {until!r}; see log_tail."
                res["log_tail"] = parse.tail(text, 40)
            if any("DPL-0036" in e["message"] for e in res["messages"]["errors"]):
                res["hint"] = ("Detailed placement failed: the die is too small or too dense to place the cells. " + (
                    'The die is sized from the macros: set DIE_AREA in `asic`, e.g. {"DIE_AREA": [0, 0, 1000, 900]}.' if p.cfg["macros"]
                    else 'Lower the core utilization: set_config(project, {"asic": {"FP_CORE_UTIL": 30}}).'))
        elif ecp:
            res["stages_completed"] = oss.stages_completed(text, job.status == "succeeded", until)
            res["results"] = oss.results(p)
        else:
            res["stages_completed"] = parse.stages_done(text)
            res["results"] = _results(p)
        res["artifacts"] = asic.artifacts(p) if is_asic else sorted(
            p.rel(f) for pat in ("*.bit", "*.bin", "*.fs", "*.dcp", "*.config", "*.asc") for f in p.build.glob(pat))
        timing = res["results"].get("timing", {})
        if res["ok"] and timing.get("timing_met") is False:
            res["hint"] = "Build finished but timing is NOT met (negative WNS). Use get_report kind=timing_paths, then fix RTL, relax the clock, or set directives."
        if res["ok"] and ecp and until == "bitstream" and not res["results"].get("pins", {}).get("assigned", True) \
                and "hint" not in res:
            res["hint"] = ("The bitstream has no pin assignment: nextpnr placed the ports itself, so it cannot be "
                           f"programmed meaningfully on a board. Add the board's pins to constraints/<top>"
                           f"{oss.fam(p).constraints}.")
        return res

    return _launch(p, "build", steps, finalize, timeout_seconds, wait_seconds)


_PARSERS: dict[str, Callable[[str], Any]] = {
    "utilization": parse.parse_utilization, "timing_summary": parse.parse_timing_summary,
    "timing_paths": parse.parse_timing_paths,
    "power": parse.parse_power, "drc": parse.parse_drc, "route_status": parse.parse_route_status,
}


def _oss_report(p: Project, kind: str, stage: str, max_chars: int) -> dict:
    """get_report for the open-source toolchains: everything comes from the last build (yosys stat, nextpnr's report)."""
    if kind not in ("utilization", "timing_summary", "timing_paths"):
        raise ToolError(f"With toolchain {p.cfg['toolchain']} get_report supports utilization (stage synth: cell counts; "
                        "route: device resources), timing_summary and timing_paths (nextpnr's report: one "
                        "critical path per clock domain; n, delay_type and regenerate do not apply).")
    if kind == "utilization" and stage == "synth":
        f = p.reports / "synth_stat.rpt"
        if not f.is_file():
            raise ToolError(f"{p.rel(f)} does not exist. Run build first.")
        text = f.read_text(errors="replace")
        parsed: Any = oss.parse_stat(text)
    else:
        if stage == "synth":
            raise ToolError(f"{kind} exists only for stage='route': run build(until='impl').")
        pnr = oss.read_pnr(p)
        f = p.reports / "pnr.json"
        if pnr is None:
            raise ToolError(f"{p.rel(f)} does not exist. Run build(until='impl') first.")
        text = f.read_text(errors="replace")
        parsed = {"utilization": lambda d: oss.parse_utilization(d, oss.fam(p).key_resources),
                  "timing_summary": oss.parse_timing, "timing_paths": oss.parse_paths}[kind](pnr)
    clipped, truncated = parse.clip(text, max_chars)
    return {"ok": True, "kind": kind, "stage": stage, "file": p.rel(f), "parsed": parsed, "text": clipped, "truncated": truncated}


@tool
def signoff(project: str = "", timeout_seconds: float = 3600, wait_seconds: float = DEFAULT_WAIT) -> dict:
    """Re-run the signoff checks on a finished build's layout, without re-synthesising, placing or routing.

    The asic flow's checks — KLayout XOR, Magic DRC, KLayout DRC, Magic spice extraction, Netgen LVS and the
    manufacturability report — start from the run's `final/state_out.json`, which already names the streamed-out
    GDS and DEF. So a run that died in Magic DRC or Netgen LVS (layout finished, signoff not) is checked in
    minutes instead of hours, and a changed check setting can be tried against the same layout.

    Returns the same `results` and `manufacturability` shape as `build`, read from the regenerated
    `final/metrics.json`. New step directories are written beside the old ones; nothing is deleted. Use
    `build(until="bitstream")` when there is no finished run to check.
    """
    p = Project.load(project)
    if p.cfg["toolchain"] != "asic":
        raise ToolError("signoff needs toolchain asic: the other toolchains have no separate check steps.")
    steps = asic.signoff_steps(p, p.design_files(), p.constraint_files()[0])

    def finalize(job: Job) -> dict:
        text, res = _base(p, job, require_marker=False)
        res["stages_completed"] = asic.stages_completed(p)
        res["results"] = asic.results(p)
        res["manufacturability"] = asic._manufacturability(p)
        res["artifacts"] = asic.artifacts(p)
        bad = {k: v for k, v in (res["manufacturability"] or {}).items() if v != "Passed"}
        if res["ok"] and bad:
            res["hint"] = f"Signoff checks ran but did not pass: {bad}. See get_report or the step logs."
        return res

    return _launch(p, "signoff", steps, finalize, timeout_seconds, wait_seconds)


@tool
def results(project: str = "") -> dict:
    """The headline numbers of the last build, read from disk: area, timing (wns_ns / whs_ns over all
    corners, timing_met), power (with the corner it reports, every corner's total in
    `total_w_by_corner`, and the full rows in `corners`) and, for the asic toolchain, signoff (DRC,
    LVS, antenna, slew / cap / fanout).

    The same shape as `build`'s `results`, without re-running anything, so a finished build can be read
    after the job's reply is gone. A run that stopped at `until="cts"` reports its post-CTS timing with
    `"stage": "cts"`. Fails when no build output is on disk.
    """
    p = Project.load(project)
    tc = p.cfg["toolchain"]
    if tc == "asic":
        r = asic.results(p)
    elif tc == "vivado":
        r = _results(p)
    else:
        r = oss.results(p)
    if not r:
        raise ToolError("No finished build on disk: run build first.")
    out: dict[str, Any] = {"ok": True, "project": p.cfg["name"], "toolchain": tc}
    if tc == "asic":
        out["stages_completed"] = asic.stages_completed(p)
    out.update(r)
    return out


@tool
def get_report(
    project: str = "", kind: str = "utilization", stage: str = "route", n: int = 10, delay_type: str = "max",
    regenerate: bool = False, max_chars: int = 6000, wait_seconds: float = DEFAULT_WAIT,
) -> dict:
    """Get a Vivado report for a finished build: parsed numbers where possible plus the (clipped) text.

    kind: utilization, utilization_hier, timing_summary, timing_paths, power, drc, methodology, cdc,
    clocks, clock_interaction, high_fanout, control_sets, io, route_status.
    stage: 'synth' (post-synthesis) or 'route' (post-implementation).
    n: number of paths / nets. Reports the build already produced are returned instantly;
    others are generated from the checkpoint (set regenerate=true after changing n or delay_type).
    With toolchain asic: utilization (stage synth: cell counts; route: area), timing_summary, timing_paths
    (worst corner; delay_type 'min' for hold), power, drc, lvs, antenna, and violations (what is wrong with DRC / LVS / antenna:
    rules, where, hints), read from the last build's run directory.
    """
    p = Project.load(project)
    if stage not in ("synth", "route"):
        raise ToolError("stage must be 'synth' or 'route'")
    if p.cfg["toolchain"] == "asic":
        return asic.report(p, kind, stage, delay_type, max_chars)
    if p.cfg["toolchain"] != "vivado":
        return _oss_report(p, kind, stage, max_chars)
    if kind == "route_status" and stage != "route":
        raise ToolError("route_status exists only for stage='route'")
    name = "route_status" if kind == "route_status" else f"{stage}_{kind}"
    out = p.reports / f"{name}.rpt"

    def result(extra: dict | None = None) -> dict:
        text = out.read_text(errors="replace")
        res: dict[str, Any] = {"ok": True, "kind": kind, "stage": stage, "file": p.rel(out), **(extra or {})}
        if kind in _PARSERS:
            res["parsed"] = _PARSERS[kind](text)
        res["text"], res["truncated"] = parse.clip(text, max_chars)
        return res

    if out.is_file() and not regenerate:
        return result()
    dcp = p.build / ("post_synth.dcp" if stage == "synth" else "post_route.dcp")
    if not dcp.is_file():
        raise ToolError(f"{p.rel(dcp)} does not exist. Run build(until='{'synth' if stage == 'synth' else 'impl'}') first.")
    p.reports.mkdir(parents=True, exist_ok=True)
    script = _write_script(p, f"report_{name}.tcl", scripts.report_tcl(p, dcp, kind, out, n, delay_type))
    steps = [Step("vivado", vivado.vivado_argv(script), p.build)]

    def finalize(job: Job) -> dict:
        _, res = _base(p, job, require_marker=True)
        return result({"job_id": job.id}) if res["ok"] and out.is_file() else res

    return _launch(p, "report", steps, finalize, 1800, wait_seconds)


@tool
def run_tcl(project: str, tcl: str, checkpoint: str = "", timeout_seconds: float = 1800, wait_seconds: float = DEFAULT_WAIT) -> dict:
    """Escape hatch: run your own Vivado Tcl in batch mode, cwd = <project>/build.

    checkpoint: '' (fresh session), 'synth' or 'route' to open that checkpoint first, so Tcl such as
    `report_timing -from [get_cells x*]` or `get_property SLICE_X [get_cells y]` works on the design.
    Output is returned in `output`. WARNING: Tcl can run arbitrary programs (`exec`); set
    KILN_DISABLE_RUN_TCL=1 to turn this tool off.
    """
    if env("KILN_DISABLE_RUN_TCL"):
        raise ToolError("run_tcl is disabled on this server (KILN_DISABLE_RUN_TCL).")
    p = Project.load(project)
    if p.cfg["toolchain"] != "vivado":
        raise ToolError("run_tcl needs toolchain vivado.")
    ckpt = None
    if checkpoint:
        if checkpoint not in ("synth", "route"):
            raise ToolError("checkpoint must be '', 'synth' or 'route'")
        ckpt = p.build / ("post_synth.dcp" if checkpoint == "synth" else "post_route.dcp")
        if not ckpt.is_file():
            raise ToolError(f"{p.rel(ckpt)} does not exist; run build first.")
    user = _write_script(p, "adhoc_user.tcl", tcl)
    script = _write_script(p, "adhoc.tcl", scripts.adhoc_wrapper(p, user, ckpt))
    steps = [Step("vivado", vivado.vivado_argv(script), p.build)]

    def finalize(job: Job) -> dict:
        text, res = _base(p, job, require_marker=True)
        out = "\n".join(l for l in text.splitlines() if not l.startswith("@@"))
        res["output"], res["truncated"] = parse.clip(out, 8000)
        return res

    return _launch(p, "tcl", steps, finalize, timeout_seconds, wait_seconds)


@tool
def program_device(project: str = "", bitstream: str = "", device_index: int = 0, confirm: bool = False,
                   board: str = "", cable: str = "", flash: bool = False) -> dict:
    """Program a connected FPGA board over JTAG. This changes real hardware: the user must have asked for it.

    Requires confirm=true. `bitstream` defaults to build/<top>.bit (.bin for ice40, .fs for gowin). With an open-source toolchain it runs
    openFPGALoader: give `board` (its -b name, e.g. 'ulx3s'; newer versions know 'icepi-zero') or `cable`
    (its -c name, e.g. 'ft231X'); `flash` writes the board's flash instead of SRAM (SRAM is lost at power-off).
    `device_index` is for Vivado only.
    """
    p = Project.load(project)
    if p.cfg["toolchain"] == "asic":
        raise ToolError("An asic design has no device to program: the result is a GDSII file (build until='bitstream').")
    if not confirm:
        raise ToolError("Programming hardware needs confirm=true. Only do this when the user asked for it.")
    ecp = p.cfg["toolchain"] != "vivado"
    ext = oss.fam(p).bit_ext if ecp else ".bit"
    bit = _file_in_project(p.root, bitstream or f"{BUILD_DIR}/{p.cfg['top']}{ext}", allow_build=True)
    if not bit.is_file() or bit.suffix != ext:
        raise ToolError(f"{p.rel(bit)} is not an existing {ext} file. Run build(until='bitstream') first.")
    if ecp:
        for v in (board, cable):
            if v and not re.fullmatch(r"[A-Za-z0-9_.\-]+", v):
                raise ToolError("board and cable may only contain letters, digits, _ . -")
        if not (board or cable):
            raise ToolError("Say which board (e.g. board='ulx3s') or cable (e.g. cable='ft231X'); `openFPGALoader --list-boards` lists them.")
        steps = [Step("openFPGALoader", oss.program_argv(bit, board, cable, flash), p.build)]
    else:
        script = _write_script(p, "program.tcl", scripts.program_tcl(bit, device_index))
        steps = [Step("vivado", vivado.vivado_argv(script), p.build)]

    def finalize(job: Job) -> dict:
        return _base(p, job, require_marker=not ecp)[1]

    return _launch(p, "program", steps, finalize, 300, 120)


@tool
def sweep(project: str = "", variable: str = "clock_mhz", values: list[float] | None = None, until: str = "impl",
          timeout_seconds: float = 7200, wait_seconds: float = DEFAULT_WAIT) -> dict:
    """asic toolchain: run the flow once per value of `variable` and report each point and the best one.

    `variable` is 'clock_mhz' or a LibreLane variable such as 'FP_CORE_UTIL' or 'PL_TARGET_DENSITY_PCT' (set for the
    run in the `asic` object); `values` are 1 to 8 numbers; `until` is 'impl' or 'bitstream'. The runs go one after
    the other in build/sweep/<i>/ (the normal build/ is untouched); a point that fails to place or route is reported,
    not fatal. `best` is the highest clock_mhz that met timing, or for other variables the smallest die that did.
    """
    p = Project.load(project)
    if p.cfg["toolchain"] != "asic":
        raise ToolError("sweep needs toolchain asic.")
    vals = list(values or [])
    steps = asic.sweep_steps(p, p.design_files(), until, p.constraint_files()[0], variable, vals)

    def finalize(job: Job) -> dict:
        res: dict[str, Any] = {"ok": job.status == "succeeded", "job_id": job.id, "status": job.status,
                               "elapsed_seconds": job.elapsed, "log": p.rel(job.log_path)}
        if job.status == "timeout":
            res["error"] = "Timed out and was killed. Raise timeout_seconds or sweep fewer values."
        res.update(asic.sweep_results(p, variable, vals, until))
        return res

    return _launch(p, "sweep", steps, finalize, timeout_seconds, wait_seconds)


@tool
def shuttle_check(project: str = "", shuttle: str = "") -> dict:
    """asic toolchain: check the last build against a shuttle slot (die size, top module, PDK, signoff, timing).

    `shuttle`: 'wafer.space/1x1', 'wafer.space/0p5x1', 'wafer.space/1x0p5', 'wafer.space/0p5x0p5' (GF180, part
    gf180mcuD) or 'chipignite/user_project_wrapper' (Caravel on sky130A). Empty lists the slots. `ready` is true when no
    check fails; the pad ring and seal ring are not checked (the result says what to do about them: the shuttle's
    template and precheck do that). Size the die to a slot with the `asic` variables FP_SIZING and DIE_AREA.
    The top's port count is checked against the slot's pad ring too: a wrapper named user_project_wrapper with 308
    ports is not a Caravel project, because the slot has 38 GPIO pads and the design needs a pinout and a bus
    bridge to fit them. A top with Caravel's own port list is counted by its pads instead: io_in/io_out/io_oeb are
    one pad three ways, and the wishbone, logic-analyzer and analog bits connect inside the Caravel harness.
    """
    if not shuttle:
        return {"ok": True, "shuttles": slots.describe()}
    p = Project.load(project)
    if p.cfg["toolchain"] != "asic":
        raise ToolError("shuttle_check needs toolchain asic.")
    m = asic.read_metrics(p)
    if m is None:
        raise ToolError("The project has no asic build: run build(until='bitstream') first.")
    stages = asic.stages_completed(p)
    t = asic.parse_timing(m) if "impl" in stages else None
    has_gds = any((asic.run_dir(p) / "final").glob("*gds/*.gds"))
    return slots.check(p, shuttle, m, stages, asic._manufacturability(p), t["timing_met"] if t else None, has_gds,
                       pads=slots.pad_pins(asic.run_dir(p)))


# -------------------------------------------------------------------- models
def _model_path(model: str) -> Path:
    ws = workspace_root()
    path = (ws / model).resolve()
    if not inside(path, ws):
        raise ToolError(f"Model {model!r} is outside the workspace {ws}.")
    return path


@tool
def gguf_inspect(model: str, board: str = "kv260", ddr_gbps: float = 0, ddr_gb: float = 0, onchip_mb: float = 0,
                 chip: str = "", die_mm2: float = 0, sram_fraction: float = 0.6) -> dict:
    """Describe a GGUF model for hardware design: architecture, hyperparameters (layers, dims, heads,
    KV heads, RoPE), tensor shapes and quantization types, bytes read per generated token, and how it
    fits `board` ('kv260', 'pynq_z2', or '' to skip): on-chip vs DDR, and a tokens/s ceiling.

    `model` is a .gguf path relative to the workspace. Shapes are GGUF order [in_features, out_features].
    For any other board, give its memory: `ddr_gbps` (peak DDR bandwidth, GB/s), `ddr_gb` (DDR size) and
    `onchip_mb` (BRAM/URAM/LUTRAM usable for weights); `board` is then ignored. Use ddr_gb=0 for no DDR.

    For a custom chip: `chip` is an open PDK ('sky130A', 'gf180mcuD', with `die_mm2`, the area available to the design)
    or a shuttle slot ('wafer.space/1x1', ...; `die_mm2` defaults to its core). The result's `chip` entry says whether the
    weights fit in on-chip SRAM (`sram_fraction` of the die), how much die they need, the MAC units the rest of the die
    holds and tokens/s from compute and from external memory (`ddr_gbps`, default 0.2). Rough planning figures.
    """
    from . import gguf_model

    if chip:
        if not 0 <= ddr_gbps <= 1000:
            raise ToolError("ddr_gbps must be 0..1000.")
        s = gguf_model.open_model(_model_path(model)).summary("")
        s["chip"] = gguf_model.chip_fit(chip, die_mm2, sram_fraction, ddr_gbps or 0.2, s)
        return s
    if ddr_gbps or ddr_gb or onchip_mb:
        if min(ddr_gbps, ddr_gb, onchip_mb) < 0 or not (ddr_gbps and ddr_gb or onchip_mb):
            raise ToolError("Custom board: give ddr_gbps and ddr_gb (and/or onchip_mb), all positive.")
        board = {"ddr_gbps": ddr_gbps, "ddr_bytes": int(ddr_gb * (1 << 30)), "onchip_bytes": int(onchip_mb * 1e6)}
    return gguf_model.open_model(_model_path(model)).summary(board)


@tool
def make_test_vectors(
    project: str, model: str, tokens: list[int] | None = None, n_generate: int = 4,
    layers: list[int] | None = None, hex_files: bool = True, activations: str = "f32",
) -> dict:
    """Run the golden reference forward pass and write every intermediate stage to <project>/vectors/.

    Starts from `tokens` (default: the BOS token) and greedily extends them by `n_generate` tokens, then
    records each stage for every position: embd, L<i>.{attn_norm, q_proj, k_proj, v_proj, q_rope, k_rope,
    attn, attn_out, resid_attn, ffn_norm, gate, up, act, ffn_down, out}, out_norm, logits.
    `layers` limits which layers are recorded. Files: <stage>.npy, and <stage>.hex (float32 bit
    patterns, one per line, for $readmemh) when hex_files. A testbench reads inputs from
    ../../vectors/ (the simulator runs in build/sim) and writes its outputs to build/sim/dump/<stage>.hex
    for compare_vectors.

    activations: 'f32' (float32 matmuls on dequantized weights), or 'q8_0', the hybrid hardware format
    (needs Q4_0/Q8_0 weights): each weight matmul quantizes its input to Q8_0 blocks and is computed
    exactly, rounded to float32 once, so a correct matmul block matches with rel_err 0. q8_0 also writes
    each recorded matmul's inputs as Q8_0 blocks (<input>.q8.d.hex / .qs.hex) and its weights
    (weights/<tensor>.d.hex / .qs.hex), listed under "matmuls" in vectors/manifest.json.
    """
    from . import gguf_model, reference

    p = Project.load(project)
    m = gguf_model.open_model(_model_path(model))
    if tokens is None:
        tokens = [int(m.field("tokenizer.ggml.bos_token_id", 1))]
    if not tokens:
        raise ToolError("tokens must not be empty.")
    if not 0 <= n_generate <= 64:
        raise ToolError("n_generate must be 0..64.")
    if layers is not None and any(not 0 <= L < m.hparams.n_layer for L in layers):
        raise ToolError(f"layers must be within 0..{m.hparams.n_layer - 1}.")
    mf = reference.write_vectors(m, p.root / "vectors", list(tokens), n_generate,
                                 None if layers is None else set(layers), hex_files, activations)
    res = {"ok": True, "dir": "vectors", "model": mf["model"], "activations": activations, "tokens": mf["tokens"],
           "text": mf["text"], "stages": len(mf["stages"]),
           "example_stages": [s["name"] + str(s["shape"]) for s in mf["stages"][:6]]}
    if "matmuls" in mf:
        res["matmuls"] = len(mf["matmuls"])
        res["example_matmul"] = mf["matmuls"][0]
    return res


@tool
def make_model_vectors(project: str, model: str, tokens: list[int] | None = None) -> dict:
    """Write the full-model flat weight layout a streaming model (llm_model.v) reads, to <project>/vectors/flat/.

    Unlike make_test_vectors, which records every per-stage intermediate, this is the layout a design that
    streams weights itself needs. For each of Q, K, V, O, G, U, D (attention q/k/v/output, ffn gate/up/down) and
    for emb (token_embd) and out (output), two files: <kind>.qs.hex, one line per Q8_0 block of 32 weights as a
    64-hex-digit word with byte 0 least significant, and <kind>.d.hex, the block's fp16 scale. Rows are ordered
    [layer][row][block], row being an output feature; emb and out are single matrices.

    Also norm_attn.hex and norm_ffn.hex (the per-layer RMSNorm weights, [layer][dim]), norm_out.hex,
    rope_cos.hex / rope_sin.hex (one row per token), ascale.hex (the attention scale 1/sqrt(head_dim)) and
    tokens.hex, all float32 bit patterns except tokens. A Q8_0 tensor keeps its own blocks rather than being
    dequantized and quantized again.

    Beat format for the w_data[63:0] port, for the testbench: per block a scale beat (w_scale=1, w_data[15:0]
    the fp16 scale, w_data[16]=0 for Q8_0) then four weight beats (w_scale=0, 8 bytes each little-endian,
    w_last on the fourth beat of the row's last block), with the host holding a beat while w_ready=0.
    """
    from . import gguf_model, reference

    p = Project.load(project)
    m = gguf_model.open_model(_model_path(model))
    if tokens is None:
        tokens = [int(m.field("tokenizer.ggml.bos_token_id", 1))]
    if not tokens:
        raise ToolError("tokens must not be empty.")
    if any(not 0 <= t < m.hparams.n_vocab for t in tokens):
        raise ToolError(f"tokens must be within 0..{m.hparams.n_vocab - 1}.")
    mf = reference.write_model_vectors(m, p.root / "vectors", list(tokens))
    return {"ok": True, "dir": "vectors/flat", "model": mf["model"], "tokens": mf["tokens"],
            "blocks": mf["blocks"], "rope": mf["rope"],
            "files": sorted(f.name for f in (p.root / "vectors" / "flat").iterdir())}


@tool
def compare_vectors(project: str = "", actual_dir: str = "build/sim/dump", rel_tol: float = 1e-3,
                    split_dump: str = "") -> dict:
    """Compare a simulation's stage dumps with the reference vectors, in pipeline order, and report
    the first stage that diverges with its worst elements (position, index, head/dim).

    `actual_dir` (relative to the project) holds <stage>.hex (float32 bit patterns, one per line;
    x/z become NaN) or <stage>.npy, named as in vectors/manifest.json. Stages may be missing, and a
    dump may cover only the first N positions. rel_tol is ||actual - expected|| / ||expected||:
    ~1e-3 for float32 hardware, ~1e-2 or looser for fp16 / fixed point.

    `split_dump` names a combined dump to split into those files first: one `kind layer pos addr data`
    line per value, kind 0 embd, 1-8 q_proj, k_proj, v_proj, q_rope, k_rope, attn, resid_attn, out (per
    layer), 9 out_norm, 10 logits, data the float32 bits in hex. A full-model testbench writes one file
    instead of one per stage.
    """
    from . import reference

    p = Project.load(project)
    d = _file_in_project(p.root, actual_dir, allow_build=True)
    split = None
    if split_dump:
        src = _file_in_project(p.root, split_dump, allow_build=True)
        if not src.is_file():
            raise ToolError(f"No combined dump at {split_dump}.")
        split = reference.split_model_dump(src, d)
    res = reference.compare(p.root / "vectors", d, rel_tol)
    if split is not None:
        res["split"] = split
    return res


# ---------------------------------------------------------------------- jobs
@tool
def job_status(job_id: str, wait_seconds: float = 0) -> dict:
    """Poll a job from build/simulate/etc. With wait_seconds, blocks until it finishes or the time passes.

    One call waits at most 600 s however large wait_seconds is, so a long build needs several polls; the
    `kiln` CLI, by contrast, waits for the whole timeout the build was given. Returns the same final result
    as the original call once done. A job started by another kiln process
    (a `kiln call` that outlived its caller) is reported from its build/jobs/<id>.json record: status,
    times and the log path, without the result itself, and it cannot be cancelled from here.
    """
    job = MANAGER.get(job_id)
    if job is None:
        rec = jobs.find_record(workspace_root(), job_id)
        if rec is not None:
            if rec.get("status") == "running" and not _pid_alive(rec.get("host_pid")):
                if _pid_alive(rec.get("pid")):
                    rec["status"] = (f"orphaned: the kiln process is gone, but its EDA process (pid {rec['pid']}) "
                                     "is still running; kill it if it is not wanted")
                else:
                    rec["status"] = "unknown: the process that ran it ended without finishing"
            rec["note"] = ("From build/jobs; the job ran in another kiln process, so this is its record, not its "
                           "result. The log has the detail, and cancel_job cannot reach it. `pid` is the EDA "
                           "process and `host_pid` the kiln process that owned it; the EDA child starts its own "
                           "session, so it can outlive a wrapper that was killed.")
            return {"ok": rec.get("ok", True), **rec}
        raise ToolError(f"Unknown job_id {job_id!r}: no running job and no build/jobs/{job_id}.json in the workspace.")
    return _await(job, wait_seconds)


def _pid_alive(pid: Any) -> bool:
    if not isinstance(pid, int):
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True         # it exists, it is just not ours to signal
    except OSError:
        return False


@tool
def cancel_job(job_id: str) -> dict:
    """Kill a running job (and its Vivado process)."""
    job = MANAGER.get(job_id)
    if job is None:
        raise ToolError(f"Unknown job_id {job_id!r}.")
    MANAGER.cancel(job)
    return _await(job, 10)
