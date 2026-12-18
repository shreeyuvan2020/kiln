"""Open-source FPGA flows: yosys (synthesis), nextpnr (place and route), a bitstream packer, Icarus
Verilog (syntax check and simulation) and openFPGALoader (programming), for the device families in
FAMILIES: Lattice ECP5, Lattice iCE40 and Gowin. A family is a table entry (tools, flags, file
extensions); adding one that nextpnr supports means adding an entry and its part-name parser.

Everything here builds command lines and parses the tools' own outputs; tools.py runs them as jobs.
Flows run in <project>/build like the Vivado ones: yosys writes synth.json and
reports/synth_stat.rpt, nextpnr writes reports/pnr.json (utilization, fmax, critical paths), and the
packer writes <top><bit_ext>.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import Project, SourceSet, ToolError
from .jobs import Step

STAGES = ("rtl", "synth", "impl", "bitstream")
SIM_TOOLS = ("iverilog", "vvp")


@dataclass(frozen=True)
class Family:
    name: str
    synth: str                      # yosys synthesis pass
    pnr: str                        # nextpnr binary
    pack: str                       # bitstream packer binary
    constraints: str                # constraint file extension
    bit_ext: str                    # bitstream file extension
    key_resources: tuple[str, ...]  # nextpnr resources always listed in build results
    clock_in_constraints: str | None  # text that marks a clock constraint in the constraint file, if the format has one
    part_help: str
    examples: tuple[str, ...]


_ECP5 = re.compile(r"^((?:um5g-|um-)?(?:12|25|45|85)k)-(CSFBGA285|CABGA256|CABGA381|CABGA554|CABGA756)(?:-([678]))?$")
# yosys's primitive libraries, read with -lib before hierarchy so a design can instantiate a PLL, DDR or
# SERDES cell instead of declaring the blackbox itself.
_LIB_VERILOG = {"ecp5": "+/ecp5/cells_bb.v", "ice40": "+/ice40/cells_sim.v", "gowin": "+/gowin/cells_sim.v"}
_ICE40 = re.compile(r"^(lp384|lp1k|lp8k|hx1k|hx8k|up5k|u4k)-([a-z]{1,3}[0-9]{1,3})$")
_GOWIN = re.compile(r"^(GW[0-9A-Za-z]+-[0-9A-Za-z]+):(GW[0-9A-Za-z\-]+(?:/[A-Za-z0-9]+)?)$")

FAMILIES: dict[str, Family] = {
    "ecp5": Family(
        "ecp5", "synth_ecp5", "nextpnr-ecp5", "ecppack", ".lpf", ".bit",
        ("TRELLIS_COMB", "TRELLIS_FF", "DP16KD", "MULT18X18D", "TRELLIS_IO"), "FREQUENCY",
        'ecp5 part must look like "25k-CABGA256-6": <device>-<package>[-<speed grade>]. Devices 12k 25k 45k 85k '
        "um-25k um-45k um-85k um5g-25k um5g-45k um5g-85k; packages CSFBGA285 CABGA256 CABGA381 CABGA554 CABGA756; "
        "speed grade 6 (default), 7 or 8.",
        ("25k-CABGA256-6", "85k-CABGA381-6")),
    "ice40": Family(
        "ice40", "synth_ice40", "nextpnr-ice40", "icepack", ".pcf", ".bin",
        ("ICESTORM_LC", "ICESTORM_RAM", "ICESTORM_DSP", "ICESTORM_SPRAM", "SB_IO"), None,
        'ice40 part must look like "up5k-sg48": <device>-<package>. Devices lp384 lp1k lp8k hx1k hx8k up5k u4k; '
        "the package is the vendor's lowercase code (sg48, tq144, ct256, cm81, ...).",
        ("up5k-sg48", "hx8k-ct256")),
    "gowin": Family(
        "gowin", "synth_gowin", "nextpnr-gowin", "gowin_pack", ".cst", ".fs",
        ("SLICE", "IOB", "BSRAM", "DSP", "RAMW"), None,
        'gowin part must look like "GW1N-9C:GW1NR-LV9QN88PC6/I5": <family>:<device>, as in Apicula\'s documentation.',
        ("GW1N-9C:GW1NR-LV9QN88PC6/I5",)),
}
_PARTS = {"ecp5": _ECP5, "ice40": _ICE40, "gowin": _GOWIN}
OPTIONAL_TOOLS = ("openFPGALoader",)
INSTALL_HINT = {
    "ecp5": "apt install yosys nextpnr-ecp5 fpga-trellis iverilog",
    "ice40": "apt install yosys nextpnr-ice40 fpga-icestorm iverilog",
    "gowin": "apt install yosys nextpnr-gowin iverilog; pip install apycula==0.8.2 for gowin_pack (its version "
             "must match nextpnr-gowin's: newer ones reject Debian's 0.7 output)",
}


def family(name: str) -> Family:
    if name not in FAMILIES:
        raise ToolError(f"No open-source flow for toolchain {name!r}; known: {sorted(FAMILIES)}.")
    return FAMILIES[name]


def fam(p: Project) -> Family:
    return family(p.cfg["toolchain"])


def install_hint(name: str) -> str:
    return (f"Install the open-source tools. Debian/Ubuntu: {INSTALL_HINT[name]}. Or use the OSS CAD Suite "
            "(https://github.com/YosysHQ/oss-cad-suite-build) and put its bin directory on PATH.")


def required_tools(f: Family) -> tuple[str, ...]:
    return ("yosys", f.pnr, f.pack, *SIM_TOOLS)


def find(name: str, family_name: str = "") -> str:
    exe = shutil.which(name)
    if not exe:
        raise ToolError(f"{name} not found on PATH. {install_hint(family_name) if family_name else ''}".strip())
    return exe


def version(tool: str) -> str | None:
    exe = shutil.which(tool)
    flag = "--version" if tool.startswith("nextpnr") else {"yosys": "-V", "iverilog": "-V"}.get(tool)
    if not exe or not flag:
        return None
    try:
        r = subprocess.run([exe, flag], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return ((r.stdout or r.stderr).strip().splitlines() or [""])[0]


def parse_part(toolchain: str, part: str) -> tuple[str, ...]:
    """ecp5 '25k-CABGA256-6' -> ('25k', 'CABGA256', '6'); ice40 'up5k-sg48' -> ('up5k', 'sg48');
    gowin 'GW1N-9C:GW1NR-LV9QN88PC6/I5' -> ('GW1N-9C', 'GW1NR-LV9QN88PC6/I5')."""
    f = family(toolchain)
    m = _PARTS[toolchain].match(part or "")
    if not m:
        raise ToolError(f.part_help)
    g = m.groups()
    return (g[0], g[1], g[2] or "6") if toolchain == "ecp5" else g


def devices(toolchain: str) -> dict[str, Any]:
    """What `part` can be, for list_parts."""
    f = family(toolchain)
    base: dict[str, Any] = {"toolchain": toolchain, "examples": list(f.examples), "help": f.part_help}
    if toolchain == "ecp5":
        base.update(devices=["12k", "25k", "45k", "85k", "um-25k", "um-45k", "um-85k", "um5g-25k", "um5g-45k", "um5g-85k"],
                    packages=["CSFBGA285", "CABGA256", "CABGA381", "CABGA554", "CABGA756"], speed_grades=["6", "7", "8"])
    elif toolchain == "ice40":
        base.update(devices=["lp384", "lp1k", "lp8k", "hx1k", "hx8k", "up5k", "u4k"])
    else:
        base["note"] = ("Examples from Apicula's documentation, for the Tang Nano 9K / 1K / 20K; only the first has been "
                        "run here: GW1N-9C:GW1NR-LV9QN88PC6/I5, GW1N-1:GW1NZ-LV1QN48C6/I5, GW2A-18C:GW2A-LV18PG256C8/I7.")
    return base


def _need_plain_paths(files: list[Path]) -> None:
    for f in files:
        if re.search(r"[\s#'\"]", str(f)):
            raise ToolError(f"Path {str(f)!r} contains a space or one of # ' \", which the scripts of these tools cannot "
                            "take. Rename the file or directory.")


def _no_vhdl(ss: SourceSet, toolchain: str) -> None:
    if ss.by_kind.get("vhdl"):
        raise ToolError(f"The {toolchain} flow takes Verilog / SystemVerilog only (VHDL would need the ghdl plugin for yosys).")


def _read_cmds(p: Project, ss: SourceSet) -> list[str]:
    flags = [f"-I {d}" for d in ss.include_dirs] + [f"-D {k}={v}" for k, v in p.cfg["defines"].items()]
    cmds = [" ".join(["read_verilog", *flags, str(x)]) for x in ss.by_kind.get("verilog", [])]
    cmds += [" ".join(["read_verilog -sv", *flags, str(x)]) for x in ss.by_kind.get("systemverilog", [])]
    return cmds


def yosys_script(p: Project, ss: SourceSet, until: str) -> str:
    c, f = p.cfg, fam(p)
    _no_vhdl(ss, f.name)
    _need_plain_paths(ss.ordered + list(ss.include_dirs))
    lines = _read_cmds(p, ss)
    # The family's primitive library has to be in the design before `hierarchy -check`: a design that
    # instantiates EHXPLLL (or a DDR/SERDES primitive) is otherwise an error, and copying the blackbox
    # declaration into user RTL is a workaround, not a design. `-lib` marks them blackboxes, so nothing
    # is elaborated and synth_<family> still maps them to the real cells.
    if f.name in _LIB_VERILOG:
        lines.insert(0, f"read_verilog -lib {_LIB_VERILOG[f.name]}")
    lines += [f"chparam -set {k} {v} {c['top']}" for k, v in c["generics"].items()]
    lines.append(f"hierarchy -check -top {c['top']}")
    if until == "rtl":  # elaborate only; -assert: undriven or undeclared wires are errors, as in Vivado
        lines += ["proc", "check -assert", "tee -o reports/synth_stat.rpt stat"]
    else:
        synth = [f.synth, f"-top {c['top']}"]
        if c["flatten_hierarchy"] == "none":
            synth.append("-noflatten")
        synth.append("-json synth.json")
        lines += [" ".join(synth), "tee -o reports/synth_stat.rpt stat"]
    return "\n".join(lines) + "\n"


def bitstream_name(p: Project) -> str:
    return p.cfg["top"] + fam(p).bit_ext


def _pnr_argv(p: Project, f: Family, constraint_files: list[Path]) -> tuple[list[str], str]:
    """nextpnr command line and the file it writes for the packer."""
    c, top = p.cfg, p.cfg["top"]
    part = parse_part(f.name, c["part"])
    cons = [a for x in constraint_files for a in ("--" + f.constraints[1:], str(x))]  # .lpf -> --lpf, .pcf -> --pcf, .cst -> --cst
    common = ["--json", "synth.json", "--report", "reports/pnr.json", "--timing-allow-fail", "--seed", "1"]
    if f.name == "ecp5":
        out = f"{top}.config"
        argv = [find(f.pnr, f.name), f"--{part[0]}", "--package", part[1], "--speed", part[2], *common,
                "--textcfg", out, "--lpf-allow-unconstrained", *cons]
    elif f.name == "ice40":
        out = f"{top}.asc"
        argv = [find(f.pnr, f.name), f"--{part[0]}", "--package", part[1], *common, "--asc", out,
                "--pcf-allow-unconstrained", *cons]
    else:  # gowin
        if len(constraint_files) > 1:
            raise ToolError("The gowin flow takes one .cst constraint file; merge them.")
        out = "pnr.json"
        argv = [find(f.pnr, f.name), "--device", part[1], "--family", part[0], *common, "--write", out, *cons]
    if c["clock_mhz"]:
        argv += ["--freq", str(c["clock_mhz"])]
    return argv, out


def _pack_argv(p: Project, f: Family, packer_input: str) -> list[str]:
    bit = bitstream_name(p)
    if f.name == "ecp5":
        return [find(f.pack, f.name), "--compress", packer_input, bit]
    if f.name == "ice40":
        return [find(f.pack, f.name), packer_input, bit]
    return [find(f.pack, f.name), "-d", parse_part("gowin", p.cfg["part"])[0], "-o", bit, packer_input]


def build_steps(p: Project, ss: SourceSet, until: str, script: Path) -> list[Step]:
    """yosys -> nextpnr -> packer, as far as `until` says. cwd is <project>/build."""
    c, f = p.cfg, fam(p)
    if until not in STAGES:
        raise ToolError(f"until must be one of {list(STAGES)}")
    if c["out_of_context"]:
        raise ToolError("out_of_context is a Vivado option; with the open-source flows every port needs a pin (or is placed automatically).")
    if not c["part"]:
        raise ToolError(f'Set "part" in fpga.json first, e.g. "{f.examples[0]}" (see list_parts).')
    parse_part(f.name, c["part"])
    if not ss:
        raise ToolError(f"No HDL sources matched {c['sources']}. Write files with write_file or fix 'sources' in fpga.json.")
    steps = [Step("yosys", [find("yosys", f.name), "-s", str(script)], p.build)]
    if until in ("rtl", "synth"):
        return steps
    cons, _ = p.constraint_files()
    _need_plain_paths(cons)
    argv, packer_input = _pnr_argv(p, f, cons)
    steps.append(Step("nextpnr", argv, p.build))
    if until == "impl":
        return steps
    steps.append(Step("pack", _pack_argv(p, f, packer_input), p.build))
    return steps


def stages_completed(log: str, ok: bool, until: str) -> list[str]:
    """Stages whose step finished: all of them on success, else every step before the one that failed."""
    steps = re.findall(r"^@@STEP (\S+)", log, re.M)
    done = steps if ok else steps[:-1]
    names = {"yosys": "rtl" if until == "rtl" else "synth", "nextpnr": "impl", "pack": "bitstream"}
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
            name = m["file"]
            if root:
                try:
                    name = str(Path(name).resolve().relative_to(root))
                except (ValueError, OSError):
                    pass
            entry.update(file=name, line=int(m["line"]))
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


def compile_steps(p: Project, ss: SourceSet, cwd: Path, exe: Callable[[str], str] = find, extra: list[Path] = []) -> list[Step]:
    """Compile-only check with iverilog (also elaborates, so undefined modules and bad ports show up).
    `exe` turns a tool name into what to run (the asic toolchain runs it inside LibreLane's environment)."""
    _no_vhdl(ss, p.cfg["toolchain"])
    return [Step("iverilog", [exe("iverilog"), "-g2012", "-t", "null", *_iverilog_flags(p, ss), *map(str, [*ss.ordered, *extra])], cwd)]


def cells_sim(f: Family) -> Path:
    """yosys's simulation models of the family's primitives (<prefix>/share/yosys/<family>/cells_sim.v)."""
    yosys = Path(find("yosys", f.name)).resolve()
    for share in (yosys.parent.parent / "share" / "yosys", Path("/usr/share/yosys"), Path("/usr/local/share/yosys")):
        if (share / f.name / "cells_sim.v").is_file():
            return share / f.name / "cells_sim.v"
    raise ToolError(f"sim_unisim: yosys's {f.name}/cells_sim.v was not found next to {yosys}.")


def sim_steps(p: Project, ss: SourceSet, sim_top: str, sim_dir: Path, exe: Callable[[str], str] = find, extra: list[Path] = []) -> list[Step]:
    """iverilog -> vvp. The testbench ends the run itself ($finish)."""
    c = p.cfg
    _no_vhdl(ss, c["toolchain"])
    files = list(map(str, [*ss.ordered, *extra]))
    if c["sim_unisim"]:
        files.append(str(cells_sim(fam(p))))
    params = [f"-P{sim_top}.{k}={v}" for k, v in c["generics"].items()]
    comp = [exe("iverilog"), "-g2012", "-s", sim_top, *params, *_iverilog_flags(p, ss), "-o", "sim.vvp", *files]
    return [Step("iverilog", comp, sim_dir), Step("vvp", [exe("vvp"), "-n", "sim.vvp"], sim_dir)]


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


def parse_utilization(pnr: dict[str, Any], key_resources: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """nextpnr's utilization in the same shape as the Vivado parser (used / available / util_pct)."""
    out = {}
    for name, u in pnr.get("utilization", {}).items():
        if u["used"] or name in key_resources:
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
        slowest = min(clocks, key=lambda c: c["fmax_mhz"])
        res["fmax_mhz"] = slowest["fmax_mhz"]          # the achieved frequency of the slowest clock
        res["target_mhz"] = slowest["constraint_mhz"]  # what it had to reach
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


# a pin assignment, per constraint format: ECP5 LOCATE COMP "x" SITE "P3"; iCE40 set_io x 3; Gowin IO_LOC "x" 3;
_PIN_LINE = {
    "ecp5": re.compile(r"^\s*LOCATE\s+COMP\b", re.M | re.I),
    "ice40": re.compile(r"^\s*set_io\b", re.M | re.I),
    "gowin": re.compile(r"^\s*IO_LOC\b", re.M | re.I),
}


def pins(p: Project) -> dict[str, Any]:
    """Whether the design's ports have pins. A constraint file with only a clock is not a pin assignment."""
    f = fam(p)
    cons, _ = p.constraint_files()
    files = [p.rel(x) for x in cons]
    count = sum(len(_PIN_LINE[f.name].findall(x.read_text(errors="replace"))) for x in cons)
    if not count:
        where = f"in {', '.join(files)}" if files else f"and no {f.constraints} file"
        return {"assigned": False, "assigned_pins": 0, "files": files, "note": (
            f"No pin is assigned {where}: nextpnr placed every port itself, so this bitstream cannot be programmed "
            f"meaningfully on a board. Add the board's pins to a {f.constraints} file, or use it as a placement "
            "experiment.")}
    return {"assigned": True, "assigned_pins": count, "files": files, "note": (
        f"{count} pins assigned. Ports missing from the {f.constraints} file are placed by nextpnr, so check the "
        "bitstream's pins against the board before programming.")}


def results(p: Project) -> dict[str, Any]:
    """Headline numbers of the last build, shaped like the Vivado `results`."""
    f = fam(p)
    out: dict[str, Any] = {}
    stat = p.reports / "synth_stat.rpt"
    if stat.is_file():
        out["synth_cells"] = parse_stat(stat.read_text(errors="replace"))
    pnr = read_pnr(p)
    if pnr:
        out["route_utilization"] = {k: v for k, v in parse_utilization(pnr, f.key_resources).items() if k in f.key_resources}
        out["timing"] = parse_timing(pnr)
        marker = f.clock_in_constraints
        cons, _ = p.constraint_files()
        if not p.cfg["clock_mhz"] and not (marker and any(marker in x.read_text(errors="replace").upper() for x in cons)):
            how = (f'add FREQUENCY PORT "clk" <n> MHZ; to a {f.constraints} file, or set clock_mhz in fpga.json' if marker
                   else "set clock_mhz in fpga.json (the constraint format has no clock constraints)")
            out["timing"].update(timing_met=None, warning=(
                f"No clock constraint: nextpnr used its default 12 MHz target, so timing_met is meaningless. To fix: {how}."))
    out["pins"] = pins(p)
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
