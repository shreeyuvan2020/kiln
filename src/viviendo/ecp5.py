"""Open-source Lattice ECP5 backend: yosys (synthesis), nextpnr-ecp5 (place and route), ecppack
(bitstream), Icarus Verilog (syntax check and simulation) and openFPGALoader (programming).

Everything here builds command lines and parses the tools' own outputs; tools.py runs them as jobs.
Flows run in <project>/build like the Vivado ones: yosys writes synth.json and
reports/synth_stat.rpt, nextpnr writes <top>.config and reports/pnr.json (utilization, fmax,
critical paths), ecppack writes <top>.bit.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import Project, SourceSet, ToolError
from .jobs import Step

STAGES = ("rtl", "synth", "impl", "bitstream")
PART = re.compile(r"^((?:um5g-|um-)?(?:12|25|45|85)k)-(CSFBGA285|CABGA256|CABGA381|CABGA554|CABGA756)(?:-([678]))?$")
PART_HELP = (
    'ecp5 part must look like "25k-CABGA256-6": <device>-<package>[-<speed grade>]. Devices 12k 25k 45k 85k '
    "um-25k um-45k um-85k um5g-25k um5g-45k um5g-85k; packages CSFBGA285 CABGA256 CABGA381 CABGA554 CABGA756; "
    "speed grade 6 (default), 7 or 8."
)
INSTALL_HINT = (
    "Install the open-source FPGA tools: on Debian/Ubuntu `apt install yosys nextpnr-ecp5 fpga-trellis "
    "openfpgaloader iverilog`, or use the OSS CAD Suite (https://github.com/YosysHQ/oss-cad-suite-build) "
    "and put its bin directory on PATH."
)
TOOLS = ("yosys", "nextpnr-ecp5", "ecppack", "iverilog", "vvp", "openFPGALoader")
# nextpnr resource names worth reporting: LUT4s, flip-flops, 18 Kbit block RAMs, 18x18 multipliers, I/O
KEY_RESOURCES = ("TRELLIS_COMB", "TRELLIS_FF", "DP16KD", "MULT18X18D", "TRELLIS_IO")


def find(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise ToolError(f"{name} not found on PATH. {INSTALL_HINT}")
    return exe


def version(tool: str) -> str | None:
    exe = shutil.which(tool)
    flag = {"yosys": "-V", "iverilog": "-V", "nextpnr-ecp5": "--version"}.get(tool)
    if not exe or not flag:
        return None
    try:
        r = subprocess.run([exe, flag], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return ((r.stdout or r.stderr).strip().splitlines() or [""])[0]


def parse_part(part: str) -> tuple[str, str, str]:
    """'25k-CABGA256-6' -> ('25k', 'CABGA256', '6')."""
    m = PART.match(part or "")
    if not m:
        raise ToolError(PART_HELP)
    return m.group(1), m.group(2), m.group(3) or "6"


def devices() -> dict[str, Any]:
    """The devices, packages and speed grades nextpnr-ecp5 accepts (the part names for fpga.json)."""
    sizes = ["12k", "25k", "45k", "85k", "um-25k", "um-45k", "um-85k", "um5g-25k", "um5g-45k", "um5g-85k"]
    pk = ["CSFBGA285", "CABGA256", "CABGA381", "CABGA554", "CABGA756"]
    return {"devices": sizes, "packages": pk, "speed_grades": ["6", "7", "8"], "format": "<device>-<package>[-<speed>]",
            "examples": ["25k-CABGA256-6", "85k-CABGA381-6"]}


def _need_plain_paths(files: list[Path]) -> None:
    for f in files:
        if re.search(r"[\s#'\"]", str(f)):
            raise ToolError(f"Path {str(f)!r} contains a space or one of # ' \", which the ecp5 tools' scripts cannot "
                            "take. Rename the file or directory.")


def _no_vhdl(ss: SourceSet) -> None:
    if ss.by_kind.get("vhdl"):
        raise ToolError("The ecp5 flow takes Verilog / SystemVerilog only (VHDL would need the ghdl plugin for yosys).")


def _read_cmds(p: Project, ss: SourceSet) -> list[str]:
    flags = [f"-I {d}" for d in ss.include_dirs] + [f"-D {k}={v}" for k, v in p.cfg["defines"].items()]
    cmds = [" ".join(["read_verilog", *flags, str(f)]) for f in ss.by_kind.get("verilog", [])]
    cmds += [" ".join(["read_verilog -sv", *flags, str(f)]) for f in ss.by_kind.get("systemverilog", [])]
    return cmds


def yosys_script(p: Project, ss: SourceSet, until: str) -> str:
    c = p.cfg
    _no_vhdl(ss)
    _need_plain_paths(ss.ordered + list(ss.include_dirs))
    lines = _read_cmds(p, ss)
    lines += [f"chparam -set {k} {v} {c['top']}" for k, v in c["generics"].items()]
    lines.append(f"hierarchy -check -top {c['top']}")
    if until == "rtl":  # elaborate only
        lines += ["proc", "check -assert", "tee -o reports/synth_stat.rpt stat"]  # -assert: undriven or undeclared wires are errors, as in Vivado
    else:
        synth = ["synth_ecp5", f"-top {c['top']}"]
        if c["flatten_hierarchy"] == "none":
            synth.append("-noflatten")
        synth.append("-json synth.json")
        lines += [" ".join(synth), "tee -o reports/synth_stat.rpt stat"]
    return "\n".join(lines) + "\n"


def build_steps(p: Project, ss: SourceSet, until: str, script: Path) -> list[Step]:
    """yosys -> nextpnr-ecp5 -> ecppack, as far as `until` says. cwd is <project>/build."""
    c = p.cfg
    if until not in STAGES:
        raise ToolError(f"until must be one of {list(STAGES)}")
    if c["out_of_context"]:
        raise ToolError("out_of_context is a Vivado option; on ecp5 every port needs a pin (or is placed automatically).")
    if not c["part"]:
        raise ToolError('Set "part" in fpga.json first, e.g. "25k-CABGA256-6" (see list_parts).')
    size, pkg, speed = parse_part(c["part"])
    if not ss:
        raise ToolError(f"No HDL sources matched {c['sources']}. Write files with write_file or fix 'sources' in fpga.json.")
    steps = [Step("yosys", [find("yosys"), "-s", str(script)], p.build)]
    if until in ("rtl", "synth"):
        return steps
    lpf, _ = p.constraint_files()
    _need_plain_paths(lpf)
    argv = [find("nextpnr-ecp5"), f"--{size}", "--package", pkg, "--speed", speed, "--json", "synth.json",
            "--textcfg", f"{c['top']}.config", "--report", "reports/pnr.json", "--timing-allow-fail",
            "--lpf-allow-unconstrained", "--seed", "1"]
    for f in lpf:
        argv += ["--lpf", str(f)]
    if c["clock_mhz"]:
        argv += ["--freq", str(c["clock_mhz"])]
    steps.append(Step("nextpnr", argv, p.build))
    if until == "impl":
        return steps
    steps.append(Step("ecppack", [find("ecppack"), "--compress", f"{c['top']}.config", f"{c['top']}.bit"], p.build))
    return steps


def stages_completed(log: str, ok: bool, until: str) -> list[str]:
    """Stages whose step finished: all of them on success, else every step before the one that failed."""
    steps = re.findall(r"^@@STEP (\S+)", log, re.M)
    done = steps if ok else steps[:-1]
    names = {"yosys": "rtl" if until == "rtl" else "synth", "nextpnr": "impl", "ecppack": "bitstream"}
    return [names[x] for x in done if x in names]


# ---------------------------------------------------------------- log messages
# yosys and nextpnr: "[file:line: ]ERROR: msg" / "[file:line: ]Warning: msg"; iverilog: "file:line: error: msg"
_MSG = re.compile(r"^(?:(?P<file>[^\s:][^:]*?):(?P<line>\d+): )?(?P<sev>ERROR|Warning|WARNING|error|warning|sorry): (?P<msg>.*)$")


def parse_messages(text: str, root: Path | None = None, max_each: int = 30) -> dict[str, Any]:
    """Errors and warnings of yosys / nextpnr / iverilog in the same shape as parse.parse_messages."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    counts = {"errors": 0, "critical_warnings": 0, "warnings": 0}
    for line in text.splitlines():
        m = _MSG.match(line)
        if not m:
            continue
        is_err = m["sev"].lower() in ("error", "sorry")
        entry: dict[str, Any] = {"id": None, "message": m["msg"].strip()}
        if m["file"]:
            f = m["file"]
            if root:
                try:
                    f = str(Path(f).resolve().relative_to(root))
                except (ValueError, OSError):
                    pass
            entry.update(file=f, line=int(m["line"]))
        key = (is_err, entry["message"], entry.get("file"), entry.get("line"))
        if key in seen:
            continue
        seen.add(key)
        counts["errors" if is_err else "warnings"] += 1
        bucket = errors if is_err else warnings
        if len(bucket) < max_each:
            bucket.append(entry)
    return {"errors": errors, "critical_warnings": [], "warnings": warnings[:10], "counts": counts, "warning_ids": {}}


# ---------------------------------------------------------------- syntax check and simulation
def _iverilog_flags(p: Project, ss: SourceSet) -> list[str]:
    return [*[a for d in ss.include_dirs for a in ("-I", str(d))],
            *[a for k, v in p.cfg["defines"].items() for a in ("-D", f"{k}={v}")]]


def compile_steps(p: Project, ss: SourceSet, cwd: Path) -> list[Step]:
    """Compile-only check with iverilog (also elaborates, so undefined modules and bad ports show up)."""
    _no_vhdl(ss)
    return [Step("iverilog", [find("iverilog"), "-g2012", "-t", "null", *_iverilog_flags(p, ss), *map(str, ss.ordered)], cwd)]


def sim_steps(p: Project, ss: SourceSet, sim_top: str, sim_dir: Path) -> list[Step]:
    """iverilog -> vvp. The testbench ends the run itself ($finish)."""
    c = p.cfg
    _no_vhdl(ss)
    files = list(map(str, ss.ordered))
    if c["sim_unisim"]:  # ECP5 primitive models shipped with yosys
        out = subprocess.run([find("yosys-config"), "--datdir"], capture_output=True, text=True, timeout=30)
        cells = Path(out.stdout.strip()) / "ecp5" / "cells_sim.v"
        if not cells.is_file():
            raise ToolError("sim_unisim: yosys's ecp5/cells_sim.v was not found.")
        files.append(str(cells))
    params = [f"-P{sim_top}.{k}={v}" for k, v in c["generics"].items()]
    comp = [find("iverilog"), "-g2012", "-s", sim_top, *params, *_iverilog_flags(p, ss), "-o", "sim.vvp", *files]
    return [Step("iverilog", comp, sim_dir), Step("vvp", [find("vvp"), "-n", "sim.vvp"], sim_dir)]


# ---------------------------------------------------------------- reports
def read_pnr(p: Project) -> dict[str, Any] | None:
    f = p.reports / "pnr.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError:
        return None


def parse_stat(text: str) -> dict[str, int]:
    """Cell counts from yosys `stat` (the last design in the report): {'TRELLIS_FF': 30, 'LUT4': 2, ...}."""
    block = text.split("=== ")[-1]
    out = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+(\$?[A-Za-z_][\w$]*)\s+(\d+)\s*$", block, re.M)}
    return {k: v for k, v in out.items() if not k.startswith("Number")}


def parse_utilization(pnr: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """nextpnr's utilization in the same shape as the Vivado parser (used / available / util_pct)."""
    out = {}
    for name, u in pnr.get("utilization", {}).items():
        if u["used"] or name in KEY_RESOURCES:
            pct = round(100.0 * u["used"] / u["available"], 2) if u["available"] else None
            out[name] = {"used": u["used"], "available": u["available"], "util_pct": pct}
    return out


def parse_timing(pnr: dict[str, Any]) -> dict[str, Any]:
    """Per clock domain: fmax, the constraint and slack = period - 1/fmax (exact for the critical path)."""
    clocks = []
    for clk, f in pnr.get("fmax", {}).items():
        period, achieved = 1000.0 / f["constraint"], 1000.0 / f["achieved"]
        clocks.append({"clock": clk, "fmax_mhz": round(f["achieved"], 2), "constraint_mhz": f["constraint"],
                       "slack_ns": round(period - achieved, 3), "met": f["achieved"] >= f["constraint"]})
    res: dict[str, Any] = {"stage": "route", "clocks": clocks}
    if clocks:
        res["wns_ns"] = min(c["slack_ns"] for c in clocks)
        res["timing_met"] = all(c["met"] for c in clocks)
    else:
        res["timing_met"] = None
        res["warning"] = "No clock domains found: timing was not analysed."
    return res


def parse_paths(pnr: dict[str, Any]) -> list[dict[str, Any]]:
    """One summary per nextpnr critical path, with the same keys as the Vivado timing_paths parser where they exist."""
    fmax = pnr.get("fmax", {})
    out = []
    for cp in pnr.get("critical_paths", []):
        segs = cp["path"]
        src = next((s["from"] for s in segs if s["type"] == "clk-to-q"), segs[0]["from"] if segs else {})
        dst = segs[-1]["to"] if segs else {}
        total = sum(s["delay"] for s in segs)
        logic = sum(s["delay"] for s in segs if s["type"] in ("logic", "clk-to-q", "setup"))
        p: dict[str, Any] = {"from_clock": cp["from"], "to_clock": cp["to"], "source": src.get("cell"),
                             "destination": dst.get("cell"), "data_path_delay_ns": round(total, 3),
                             "logic_ns": round(logic, 3), "route_ns": round(total - logic, 3),
                             "logic_levels": sum(1 for s in segs if s["type"] == "logic")}
        key = cp["from"].split(" ", 1)[-1]
        if cp["from"] == cp["to"] and key in fmax:
            p["slack_ns"] = round(1000.0 / fmax[key]["constraint"] - total, 3)
            p["met"] = p["slack_ns"] >= 0
        else:
            p["slack_ns"], p["met"], p["unconstrained"] = None, None, True  # async or cross-domain
        out.append(p)
    return out


def results(p: Project) -> dict[str, Any]:
    """Headline numbers of the last build, shaped like the Vivado `results`."""
    out: dict[str, Any] = {}
    stat = p.reports / "synth_stat.rpt"
    if stat.is_file():
        out["synth_cells"] = parse_stat(stat.read_text(errors="replace"))
    pnr = read_pnr(p)
    if pnr:
        out["route_utilization"] = {k: v for k, v in parse_utilization(pnr).items() if k in KEY_RESOURCES}
        out["timing"] = parse_timing(pnr)
        lpf, _ = p.constraint_files()
        if not p.cfg["clock_mhz"] and not any("FREQUENCY" in f.read_text(errors="replace").upper() for f in lpf):
            out["timing"].update(timing_met=None, warning=(
                'No clock constraint: nextpnr used its default 12 MHz target, so timing_met is meaningless. Add '
                'FREQUENCY PORT "clk" <n> MHZ; to a .lpf file, or set clock_mhz in fpga.json.'))
    return out


# ---------------------------------------------------------------- programming
def program_argv(bit: Path, board: str, cable: str, flash: bool) -> list[str]:
    argv = [find("openFPGALoader")]
    if board:
        argv += ["-b", board]
    elif cable:
        argv += ["-c", cable]
    if flash:
        argv.append("--write-flash")
    return argv + [str(bit)]
