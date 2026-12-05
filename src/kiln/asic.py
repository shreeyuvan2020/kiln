"""ASIC flow: LibreLane (open-source RTL to GDSII: Yosys, OpenROAD, Magic, KLayout, Netgen) on the
sky130A PDK; a PDK is a table entry in PDKS.

Everything here builds command lines and reads LibreLane's own outputs; tools.py runs them as jobs.
fpga.json's `part` is the PDK, `clock_mhz` sets LibreLane's CLOCK_PERIOD, an optional .sdc in constraints/
replaces the generated one, and the `asic` object passes any other LibreLane configuration variable through.
A build writes <project>/build/librelane/config.json and runs LibreLane there; its run directory is
build/librelane/runs/run, whose final/metrics.json (or the last finished step's state_out.json, when the
flow stopped early) holds every number the results are made from.

LibreLane is found through LIBRELANE_DIR (a LibreLane clone: its Nix shell is entered for every command,
which also provides iverilog for check_syntax and simulate), else `librelane` on PATH (already inside that
environment).
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import Project, SourceSet, ToolError
from .jobs import Step

STAGES = ("rtl", "synth", "impl", "bitstream")
RUN_TAG = "run"
# `--to` step per stage: rtl = lint checked, synth = netlist checked, impl = routed and timed (parasitics
# extracted), bitstream = the whole flow, i.e. signed-off GDSII.
_TO = {"rtl": "Checker.LintErrors", "synth": "Checker.NetlistAssignStatements", "impl": "OpenROAD.STAPostPNR", "bitstream": None}
PDKS = {"sky130A": "sky130_fd_sc_hd"}                      # PDK -> its default standard cell library
PART_HELP = 'asic part is the PDK: "sky130A".'
RESERVED = {"DESIGN_NAME", "VERILOG_FILES", "VERILOG_INCLUDE_DIRS", "VERILOG_DEFINES", "SYNTH_PARAMETERS",
            "PNR_SDC_FILE", "SIGNOFF_SDC_FILE", "CLOCK_PERIOD"}
_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
_STR = re.compile(r"^[A-Za-z0-9_.\-]+$")
INSTALL_HINT = ("Install LibreLane with Nix (https://librelane.readthedocs.io/en/stable/installation/nix_installation/), "
                "clone https://github.com/librelane/librelane and set LIBRELANE_DIR to the clone, or start the server "
                "inside a LibreLane environment so that `librelane` is on PATH.")


def parse_part(part: str) -> str:
    if part not in PDKS:
        raise ToolError(PART_HELP)
    return part


def devices() -> dict[str, Any]:
    return {"toolchain": "asic", "examples": list(PDKS), "help": PART_HELP, "pdks": dict(PDKS),
            "note": "The standard cell library is the PDK's default; clock_mhz sets the clock period; set other LibreLane "
                    'variables in the `asic` object of fpga.json, e.g. {"FP_CORE_UTIL": 30}.'}


def validate_overrides(asic: Any) -> None:
    """The `asic` object: LibreLane variables, as JSON numbers / bools / null / plain words / lists of those.
    Strings cannot hold ':' or '/', so `dir::` and `expr::` references and absolute paths stay out."""
    def ok(v: Any) -> bool:
        if isinstance(v, bool) or v is None:
            return True
        if isinstance(v, (int, float)):
            return math.isfinite(v)
        return isinstance(v, str) and _STR.match(v) is not None

    if not isinstance(asic, dict):
        raise ToolError("fpga.json: asic must be an object of LibreLane variables, e.g. {\"FP_CORE_UTIL\": 30}")
    for k, v in asic.items():
        if not _KEY.match(k):
            raise ToolError(f"fpga.json: asic key {k!r} must be a LibreLane variable name such as FP_CORE_UTIL")
        if k in RESERVED:
            raise ToolError(f"fpga.json: asic key {k} is set from the rest of fpga.json "
                            "(top, sources, include_dirs, defines, generics, constraints, clock_mhz).")
        if not (ok(v) or isinstance(v, list) and all(ok(x) for x in v)):
            raise ToolError(f"fpga.json: asic value for {k} must be a number, true/false, null, a plain word "
                            "(letters, digits, _ . -) or a list of those.")


# ---------------------------------------------------------------- the LibreLane environment
def _prefix() -> list[str]:
    """What runs a command inside the LibreLane environment: nix-shell on the clone's shell.nix, or nothing when
    librelane is already on PATH."""
    d = os.environ.get("LIBRELANE_DIR")
    if d:
        shell = Path(d).expanduser() / "shell.nix"
        if not shell.is_file():
            raise ToolError(f"LIBRELANE_DIR={d} has no shell.nix: it must be a clone of https://github.com/librelane/librelane.")
        nix = shutil.which("nix-shell")
        if not nix:
            raise ToolError("nix-shell not found on PATH (LIBRELANE_DIR is set). Install Nix, or add its bin directory "
                            "(/nix/var/nix/profiles/default/bin) to the server's PATH.")
        bash = shutil.which("bash")     # nix-shell otherwise looks bash up in <nixpkgs> and prints an error when there is none
        return ["env", f"NIX_BUILD_SHELL={bash}", nix, str(shell), "--run"] if bash else [nix, str(shell), "--run"]
    if shutil.which("librelane"):
        return []
    raise ToolError(f"LibreLane not found. {INSTALL_HINT}")


def in_env(argv: list[str]) -> list[str]:
    """`argv` run inside the LibreLane environment (COLUMNS keeps its console output from wrapping)."""
    cmd = ["env", "COLUMNS=200", *argv]
    prefix = _prefix()
    return [*prefix, shlex.join(cmd)] if prefix else cmd


def wrap(steps: list[Step]) -> list[Step]:
    return [Step(s.name, in_env(s.argv), s.cwd) for s in steps]


def exe(name: str) -> str:
    return name       # tools are looked up inside the environment, not on the server's PATH


def version() -> str | None:
    try:
        r = subprocess.run(in_env(["librelane", "--version"]), capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired, ToolError):
        return None
    return next((l.strip() for l in r.stdout.splitlines() if l.startswith("LibreLane")), None)


def pdk_installed(pdk: str) -> bool:
    root = Path(os.environ.get("PDK_ROOT") or "~/.ciel").expanduser()
    return any(root.glob(f"**/{pdk}/libs.tech")) if root.is_dir() else False


# ---------------------------------------------------------------- build
def run_dir(p: Project) -> Path:
    return p.build / "librelane" / "runs" / RUN_TAG


def config_json(p: Project, ss: SourceSet, constraint_files: list[Path]) -> dict[str, Any]:
    c = p.cfg
    cfg: dict[str, Any] = {"DESIGN_NAME": c["top"], "VERILOG_FILES": [str(f) for f in ss.ordered]}
    if ss.include_dirs:
        cfg["VERILOG_INCLUDE_DIRS"] = [str(d) for d in ss.include_dirs]
    if c["defines"]:
        cfg["VERILOG_DEFINES"] = [f"{k}={v}" for k, v in c["defines"].items()]
    if c["generics"]:
        cfg["SYNTH_PARAMETERS"] = [f"{k}={v}" for k, v in c["generics"].items()]
    if c["clock_mhz"]:
        cfg["CLOCK_PERIOD"] = round(1000.0 / c["clock_mhz"], 4)
    if constraint_files:
        cfg["PNR_SDC_FILE"] = cfg["SIGNOFF_SDC_FILE"] = str(constraint_files[0])
    cfg["CLOCK_PORT"] = "clk"      # LibreLane's default port name is not clk; override in `asic` if the clock is named otherwise
    return {**cfg, **c["asic"]}


def build_steps(p: Project, ss: SourceSet, until: str, constraint_files: list[Path]) -> list[Step]:
    """One LibreLane run, as far as `until` says. Writes build/librelane/config.json; cwd is build/librelane."""
    c = p.cfg
    if until not in STAGES:
        raise ToolError(f"until must be one of {list(STAGES)}")
    if c["out_of_context"]:
        raise ToolError("out_of_context is a Vivado option; LibreLane places every port as a pin.")
    if ss.by_kind.get("vhdl"):
        raise ToolError("The asic flow takes Verilog / SystemVerilog only.")
    if not c["part"]:
        raise ToolError('Set "part" in fpga.json first: "sky130A" (see list_parts).')
    pdk = parse_part(c["part"])
    if not ss:
        raise ToolError(f"No HDL sources matched {c['sources']}. Write files with write_file or fix 'sources' in fpga.json.")
    if len(constraint_files) > 1:
        raise ToolError("The asic flow takes one .sdc constraint file; merge them.")
    for f in [*ss.ordered, *ss.include_dirs, *constraint_files]:
        if re.search(r"[\s#'\"]", str(f)):
            raise ToolError(f"Path {str(f)!r} contains a space or one of # ' \", which LibreLane's scripts cannot take. "
                            "Rename the file or directory.")
    work = p.build / "librelane"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    config = work / "config.json"
    config.write_text(json.dumps(config_json(p, ss, constraint_files), indent=2) + "\n")
    argv = ["librelane", str(config), "--pdk", pdk, "--run-tag", RUN_TAG, "--overwrite", "--hide-progress-bar",
            "--log-level", "VERBOSE", "--jobs", str(c["jobs"])]
    if _TO[until]:
        argv += ["--to", _TO[until]]
    return [Step("librelane", in_env(argv), work)]


def stages_completed(p: Project) -> list[str]:
    """Stages whose last step wrote its state: read from the run directory, so it is right after a failure too."""
    rd = run_dir(p)

    def done(pattern: str) -> bool:
        return any((d / "state_out.json").is_file() for d in rd.glob(pattern))

    marks = [("rtl", "*-checker-linterrors"), ("synth", "*-checker-netlistassignstatements"),
             ("impl", "*-openroad-stapostpnr"), ("bitstream", "*-misc-reportmanufacturability")]
    out = []
    for stage, pattern in marks:
        if not done(pattern):
            break
        out.append(stage)
    return out


def artifacts(p: Project) -> list[str]:
    final = run_dir(p) / "final"
    pats = ("gds/*.gds", "lef/*.lef", "def/*.def", "pnl/*.v", "nl/*.v", "sdc/*.sdc", "spice/*.spice", "render/*.png", "metrics.json")
    return sorted(p.rel(f) for pat in pats for f in final.glob(pat))


# ---------------------------------------------------------------- log messages
# Verilator "%Error: f.v:9:31: msg", "%Warning-UNUSEDSIGNAL: f.v:3:5: msg"; yosys / iverilog "f.v:2: ERROR: msg"
_VERILATOR = re.compile(r"^%(?P<sev>Error|Warning)(?:-(?P<id>[A-Z0-9_]+))?: (?P<file>[^\s:][^:]*?):(?P<line>\d+):(?:\d+:)? (?P<msg>.*)$")
_YOSYS = re.compile(r"^(?:(?P<file>[^\s:][^:]*?):(?P<line>\d+): )?(?P<sev>ERROR|Warning|WARNING|error|warning|sorry): (?P<msg>.*)$")
# LibreLane's own console: "[22:29:12] ERROR    message        checker.py:127" and 20-space continuation lines
_LL = re.compile(r"^\[\d\d:\d\d:\d\d\] (?P<sev>ERROR|CRITICAL)\s+(?P<msg>.*?)(?:\s+\S+\.py:\d+)?\s*$")
TIMING_FAIL = re.compile(r"(Setup|Hold) violations found")


def run_logs(p: Project) -> str:
    """The lint and yosys logs of the run: they carry file:line, which LibreLane's own console does not."""
    out = []
    for f in sorted(run_dir(p).glob("*/*.log")):
        if re.search(r"lint|yosys", f.name):
            out.append(f.read_text(errors="replace"))
    return "\n".join(out)


def _console_errors(text: str) -> list[str]:
    """LibreLane's own ERROR messages (continuation lines joined), without its boilerplate."""
    msgs: list[str] = []
    cont = False
    for line in text.splitlines():
        m = _LL.match(line)
        if m:
            msgs.append(m["msg"])
            cont = True
        elif cont and line.startswith(" " * 20) and line.strip():
            msgs[-1] += " " + line.strip()
        else:
            cont = False
    msgs = [re.sub(r"^The following error was encountered while running the flow:\s*", "", x) for x in msgs]
    return [x for x in msgs if x and x != "LibreLane will now quit."]


def parse_messages(text: str, root: Path | None = None, max_each: int = 30) -> dict[str, Any]:
    """Errors and warnings from LibreLane's console and the lint / yosys / iverilog logs, in the shape of
    parse.parse_messages. Setup / hold violations are not errors: the flow finished and timing_met says so."""
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    counts = {"errors": 0, "critical_warnings": 0, "warnings": 0}

    def add(is_err: bool, msg: str, file: str | None = None, line: int | None = None, id_: str | None = None) -> None:
        if file and root:
            try:
                file = str(Path(file).resolve().relative_to(root))
            except (ValueError, OSError):
                pass
        key = (is_err, msg, file, line)
        if key in seen:
            return
        seen.add(key)
        counts["errors" if is_err else "warnings"] += 1
        entry: dict[str, Any] = {"id": id_, "message": msg}
        if file:
            entry.update(file=file, line=line)
        bucket = errors if is_err else warnings
        if len(bucket) < max_each:
            bucket.append(entry)

    for line in text.splitlines():
        m = _VERILATOR.match(line)
        if m:
            add(m["sev"] == "Error", m["msg"].strip(), m["file"], int(m["line"]), m["id"])
            continue
        m = _YOSYS.match(line)
        if m:
            add(m["sev"].lower() in ("error", "sorry"), m["msg"].strip(), m["file"], int(m["line"]) if m["file"] else None)
    for msg in _console_errors(text):
        if not TIMING_FAIL.search(msg):
            add(True, msg)
    return {"errors": errors, "critical_warnings": [], "warnings": warnings[:10], "counts": counts, "warning_ids": {}}


def timing_failed_only(text: str) -> bool:
    """The flow ran to the end and its only complaint is setup / hold violations (LibreLane exits 2 then)."""
    return bool(TIMING_FAIL.search(" ".join(_console_errors(text))))


# ---------------------------------------------------------------- results
def read_metrics(p: Project) -> dict[str, Any] | None:
    """final/metrics.json, or the metrics of the last step that finished when the flow stopped before the end."""
    rd = run_dir(p)
    final = rd / "final" / "metrics.json"
    states = [final] + [d / "state_out.json" for d in sorted(rd.glob("[0-9]*"), reverse=True)]
    for f in states:
        if f.is_file():
            try:
                data = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            return data if f == final else data.get("metrics")
    return None


def _num(v: Any, digits: int = 3) -> Any:
    return round(v, digits) if isinstance(v, float) else v


def _pick(m: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    return {out: _num(m[key]) for out, key in names.items() if key in m}


def parse_area(m: dict[str, Any]) -> dict[str, Any]:
    out = _pick(m, {"die_area_um2": "design__die__area", "core_area_um2": "design__core__area", "io_pins": "design__io",
                    "sequential_cells": "design__instance__count__class:sequential_cell"})
    out["cells"] = m.get("design__instance__count__stdcell", m.get("design__instance__count"))
    out["cell_area_um2"] = _num(m.get("design__instance__area__stdcell", m.get("design__instance__area")))
    if "design__instance__utilization" in m:
        out["utilization_pct"] = round(100 * m["design__instance__utilization"], 1)
    return {k: v for k, v in out.items() if v is not None}


def parse_timing(m: dict[str, Any], clock_period_ns: float | None = None) -> dict[str, Any] | None:
    """Worst slacks over all corners (wns_ns = setup, whs_ns = hold; positive is met) and one row per corner."""
    if "timing__setup__ws" not in m:
        return None
    rows: dict[str, dict[str, Any]] = {}
    for key, v in m.items():
        g = re.fullmatch(r"timing__(setup|hold)__ws__corner:(.+)", key)
        if g:
            rows.setdefault(g[2], {"corner": g[2]})[f"{g[1]}_ws_ns"] = _num(v)
        g = re.fullmatch(r"timing__(setup|hold)_vio__count__corner:(.+)", key)
        if g:
            rows.setdefault(g[2], {"corner": g[2]})[f"{g[1]}_violations"] = v
    setup_vio, hold_vio = m.get("timing__setup_vio__count", 0), m.get("timing__hold_vio__count", 0)
    if m["timing__setup__ws"] > 1e30:       # OpenSTA's "no paths": the clock port is not a clock port of the design
        return {"stage": "route", "timing_met": None, "corners": list(rows.values()),
                "warning": "No timing paths were analysed: the clock was not found. Set CLOCK_PORT in `asic` to the "
                           "design's clock input (default clk), or give an .sdc."}
    t: dict[str, Any] = {"stage": "route", "wns_ns": _num(m["timing__setup__ws"]), "whs_ns": _num(m.get("timing__hold__ws")),
                         "tns_ns": _num(m.get("timing__setup__tns")), "setup_violations": setup_vio, "hold_violations": hold_vio,
                         "timing_met": setup_vio == 0 and hold_vio == 0, "corners": list(rows.values())}
    if clock_period_ns:
        t["clock_period_ns"] = clock_period_ns
    return t


def parse_power_rpt(text: str) -> dict[str, float] | None:
    """The Total row of OpenSTA's report_power: internal, switching, leakage, total, in watts."""
    m = re.search(r"^Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+[\d.]+%", text, re.M)
    if not m:
        return None
    a, b, c, d = (float(x) for x in m.groups())
    return {"internal_w": a, "switching_w": b, "leakage_w": c, "total_w": d}


def _post_pnr_dir(p: Project) -> Path | None:
    return next(iter(sorted(run_dir(p).glob("*-openroad-stapostpnr"))), None)


def read_power(p: Project) -> dict[str, Any] | None:
    d = _post_pnr_dir(p)
    if not d:
        return None
    corners = {}
    for f in sorted(d.glob("*/power.rpt")):
        parsed = parse_power_rpt(f.read_text(errors="replace"))
        if parsed:
            corners[f.parent.name] = parsed
    if not corners:
        return None
    head = next((c for c in corners if c.startswith("nom_tt")), next(iter(corners)))
    return {"corner": head, **corners[head], "total_w_by_corner": {c: v["total_w"] for c, v in corners.items()}}


def parse_manufacturability(text: str) -> dict[str, str]:
    """'* DRC\\nPassed ✅' -> {'drc': 'Passed'} (also Antenna, LVS)."""
    return {m[1].lower(): m[2] for m in re.finditer(r"^\* (\w+)\s*\n(\w+)", text, re.M)}


def parse_signoff(m: dict[str, Any], manufacturability: dict[str, str] | None = None) -> dict[str, Any]:
    out = _pick(m, {
        "route_drc_errors": "route__drc_errors", "magic_drc_errors": "magic__drc_error__count",
        "klayout_drc_errors": "klayout__drc_error__count", "xor_differences": "design__xor_difference__count",
        "lvs_errors": "design__lvs_error__count", "lvs_net_differences": "design__lvs_net_difference__count",
        "lvs_device_differences": "design__lvs_device_difference__count", "lvs_unmatched_pins": "design__lvs_unmatched_pin__count",
        "antenna_violating_nets": "antenna__violating__nets", "antenna_violating_pins": "antenna__violating__pins",
        "disconnected_pins": "design__disconnected_pin__count", "illegal_overlaps": "magic__illegal_overlap__count",
        "max_slew_violations": "design__max_slew_violation__count", "max_cap_violations": "design__max_cap_violation__count",
        "max_fanout_violations": "design__max_fanout_violation__count", "power_grid_violations": "design__power_grid_violation__count",
    })
    if manufacturability:
        out["manufacturability"] = manufacturability
    return out


def _manufacturability(p: Project) -> dict[str, str] | None:
    f = next(iter(run_dir(p).glob("*-misc-reportmanufacturability/manufacturability.rpt")), None)
    return parse_manufacturability(f.read_text(errors="replace")) if f else None


def _clock_period(p: Project) -> float | None:
    try:
        return json.loads((run_dir(p) / "resolved.json").read_text()).get("CLOCK_PERIOD")
    except (OSError, json.JSONDecodeError):
        return None


def results(p: Project) -> dict[str, Any]:
    """Headline numbers of the last build, shaped like the other toolchains' `results`: area, timing, power
    (after `impl`) and signoff (DRC, LVS, antenna: after the full flow)."""
    m = read_metrics(p)
    if not m:
        return {}
    out: dict[str, Any] = {"area": parse_area(m)}
    if "impl" not in stages_completed(p):      # a flow that stopped earlier has only mid-flow estimates: no verdict
        return out
    t = parse_timing(m, _clock_period(p))
    if t:
        if not p.cfg["clock_mhz"] and not p.constraint_files()[0] and not p.cfg["asic"].get("CLOCK_PERIOD"):
            t["note"] = ("No clock_mhz and no .sdc: LibreLane's default 10 ns clock on port clk was used. "
                         "Set clock_mhz in fpga.json (and CLOCK_PORT in `asic` if the clock is not named clk).")
        out["timing"] = t
    power = read_power(p)
    if power:
        out["power"] = power
    sign = parse_signoff(m, _manufacturability(p))
    if sign:
        out["signoff"] = sign
    return out


# ---------------------------------------------------------------- get_report
def _text(f: Path | None) -> str:
    return f.read_text(errors="replace") if f and f.is_file() else ""


def parse_stat(text: str) -> dict[str, int]:
    """Cell counts from yosys `stat` in LibreLane's synthesis report: {'sky130_fd_sc_hd__dfrtp_2': 64, ...}."""
    return {m[2]: int(m[1]) for m in re.finditer(r"^\s+(\d+)\s+[\d.eE+]+\s+(\S+)\s*$", text, re.M) if m[2] != "cells"}


def parse_paths(text: str) -> list[dict[str, Any]]:
    """Startpoint, endpoint and slack of each path in an OpenSTA max.rpt / min.rpt."""
    paths = []
    for block in re.split(r"(?=^Startpoint: )", text, flags=re.M):
        s, e = re.search(r"^Startpoint: (.*)$", block, re.M), re.search(r"^Endpoint: (.*)$", block, re.M)
        sl = re.search(r"^\s*(-?[\d.]+)\s+slack \((MET|VIOLATED)\)", block, re.M)
        if s and e and sl:
            g = re.search(r"^Path Group: (.*)$", block, re.M)
            paths.append({"startpoint": s[1], "endpoint": e[1], "path_group": g[1] if g else None,
                          "slack_ns": float(sl[1]), "met": sl[2] == "MET"})
    return paths


def report(p: Project, kind: str, stage: str, delay_type: str, max_chars: int) -> dict[str, Any]:
    """get_report for the asic toolchain: parsed numbers plus the text of LibreLane's own report file."""
    from . import parse

    rd = run_dir(p)
    m = read_metrics(p)
    if m is None:
        raise ToolError(f"{p.rel(rd)} has no results. Run build first.")
    f: Path | None
    if kind == "utilization":
        f = next(iter(rd.glob("*-yosys-synthesis/reports/stat.rpt")), None)
        parsed: Any = parse_stat(_text(f)) if stage == "synth" else parse_area(m)
        if stage == "synth" and not f:
            raise ToolError("No synthesis report: run build first.")
        f = f if stage == "synth" else next(iter(rd.glob("final/metrics.json")), None)
    elif kind in ("timing_summary", "timing_paths"):
        d = _post_pnr_dir(p)
        if not d:
            raise ToolError("Timing reports exist after build(until='impl') or 'bitstream'.")
        if kind == "timing_summary":
            f, parsed = d / "summary.rpt", parse_timing(m, _clock_period(p))
        else:
            hold = delay_type == "min"
            key = "timing__hold__ws__corner:" if hold else "timing__setup__ws__corner:"
            corner = min((k[len(key):] for k in m if k.startswith(key)), key=lambda c: m[key + c])
            f = d / corner / ("min.rpt" if hold else "max.rpt")
            parsed = {"corner": corner, "paths": parse_paths(_text(f))}
    elif kind == "power":
        parsed = read_power(p)
        d = _post_pnr_dir(p)
        f = d / parsed["corner"] / "power.rpt" if d and parsed else None
        if not parsed:
            raise ToolError("Power is reported after build(until='impl') or 'bitstream'.")
    elif kind in ("drc", "lvs", "antenna"):
        parsed = parse_signoff(m, _manufacturability(p))
        names = {"drc": "*-magic-drc/reports/drc.magic.rpt", "lvs": "*-netgen-lvs/reports/lvs.netgen.rpt",
                 "antenna": "*-openroad-checkantennas-1/reports/antenna_summary.rpt"}
        f = next(iter(rd.glob(names[kind])), None)
        if not f:
            raise ToolError(f"{kind} is checked by the full flow: run build(until='bitstream').")
    else:
        raise ToolError("With toolchain asic get_report supports utilization (stage synth: cell counts; route: area), "
                        "timing_summary, timing_paths (worst corner; delay_type 'min' for hold), power, drc, lvs and antenna.")
    if not f or not f.is_file():
        raise ToolError(f"The {kind} report does not exist for this build; run build first.")
    text, truncated = parse.clip(f.read_text(errors="replace"), max_chars)
    return {"ok": True, "kind": kind, "stage": stage, "file": p.rel(f), "parsed": parsed, "text": text, "truncated": truncated}
