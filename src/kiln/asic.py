"""ASIC flow: LibreLane (open-source RTL to GDSII: Yosys, OpenROAD, Magic, KLayout, Netgen) on the
the sky130A and gf180mcuD PDKs; a PDK is a table entry in PDKS.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Project, SourceSet, ToolError
from .jobs import Step

STAGES = ("rtl", "synth", "cts", "impl", "bitstream")
RUN_TAG = "run"
# `--to` step per stage: rtl = lint checked, synth = netlist checked, cts = clock tree and the post-CTS
# timing report (the cheap place to catch a clock that is too fast, before routing and signoff),
# impl = routed and timed (parasitics extracted), bitstream = the whole flow, i.e. signed-off GDSII.
# STAMidPNR is suffixed per occurrence in a run; -1 is the one after CTS, -2 the one after the resizer.
_TO = {"rtl": "Checker.LintErrors", "synth": "Checker.NetlistAssignStatements",
       "cts": "OpenROAD.STAMidPNR-1", "impl": "OpenROAD.STAPostPNR", "bitstream": None}


@dataclass(frozen=True)
class Pdk:
    scl: str            # the standard cell library LibreLane uses by default
    corner: str         # the typical corner: power report, default SDF
    clock_mhz: int      # clock of the counter template
    macros: bool        # SRAM macros known (SRAM_MACROS)
    klayout_drc: bool   # LibreLane has a KLayout DRC deck for it
    sram_kb_mm2: float  # KB per mm^2 of the PDK's densest SRAM macro (from its LEF size); for sizing estimates
    mac_die_um2: float  # die area per unpipelined 8x8 multiply + 24-bit accumulate (MAC), as kiln measured it (utilization ~55%)
    mac_mhz: float      # the clock that unpipelined MAC met


# SRAM: sky130 sky130_sram_2kbyte_1rw1r_32x512_8 (683.1 x 416.54 um, 2 KB); gf180 sram512x8m8wm1 (431.86 x 484.88 um, 512 B).
PDKS = {"sky130A": Pdk("sky130_fd_sc_hd", "nom_tt_025C_1v80", 100, True, True, 7.2, 21_600, 85),
        "gf180mcuD": Pdk("gf180mcu_fd_sc_mcu7t5v0", "nom_tt_025C_5v00", 50, False, False, 2.45, 43_700, 43)}   # 5 V, 5 metal layers
PART_HELP = 'asic part is the PDK: "sky130A" (SkyWater 130 nm) or "gf180mcuD" (GlobalFoundries 180 nm, as on wafer.space).'
RESERVED = {"DESIGN_NAME", "VERILOG_FILES", "VERILOG_INCLUDE_DIRS", "VERILOG_DEFINES", "SYNTH_PARAMETERS",
            "PNR_SDC_FILE", "SIGNOFF_SDC_FILE", "CLOCK_PERIOD", "MACROS"}
# The OpenRAM SRAM macros of the sky130A PDK (libs.ref/sky130_sram_macros): name -> (word bits, words).
SRAM_MACROS = {"sky130_sram_1kbyte_1rw1r_32x256_8": (32, 256), "sky130_sram_1kbyte_1rw1r_8x1024_8": (8, 1024),
               "sky130_sram_2kbyte_1rw1r_32x512_8": (32, 512)}
MACRO_MARGIN_UM = 60          # default gap around macros (room for the power ring and pins)
MACRO_LOGIC_BAND_UM = 250     # default die height left above the macros for the design's own logic
ORIENTATIONS = ("N", "S", "FN", "FS")      # no 90-degree turns: the macros' LEF sizes are used as they are
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
# A plain word, or a glob: LibreLane's EXTRA_EXCLUDED_CELLS and friends take `sky130_fd_sc_hd__clkdlybuf*`,
# and listing eight cell names by hand to say "these eight" is how a typo gets in.
_STR = re.compile(r"^[A-Za-z0-9_.*?\-]+$")
INSTALL_HINT = ("Install LibreLane with Nix (https://librelane.readthedocs.io/en/stable/installation/nix_installation/), "
                "clone https://github.com/librelane/librelane and set LIBRELANE_DIR to the clone, or start the server "
                "inside a LibreLane environment so that `librelane` is on PATH.")


def parse_part(part: str) -> str:
    if part not in PDKS:
        raise ToolError(PART_HELP)
    return part


def devices() -> dict[str, Any]:
    macros = {}
    for name, (bits, words) in SRAM_MACROS.items():
        macros[name] = {"bits": bits, "words": words, "bytes": bits * words // 8}
        try:
            w, h = macro_size(name)
            macros[name].update(width_um=w, height_um=h, area_mm2=round(w * h / 1e6, 3))
        except ToolError:
            pass
    return {"toolchain": "asic", "examples": list(PDKS), "help": PART_HELP, "pdks": {k: v.scl for k, v in PDKS.items()},
            "sram_macros": macros,
            "note": "The standard cell library is the PDK's default; clock_mhz sets the clock period; set other LibreLane "
                    'variables in the `asic` object of fpga.json, e.g. {"FP_CORE_UTIL": 30}. On-chip memory is an SRAM '
                    "macro from sram_macros, instantiated in the RTL and declared in the `macros` object of fpga.json "
                    "(they are large: about 5-7 KB per mm^2). Macros exist for sky130A only."}


def validate_overrides(asic: Any) -> None:
    """The `asic` object: LibreLane variables, as JSON numbers / bools / null / words / lists / objects of those.

    A word may be a glob (`sky130_fd_sc_hd__clkdlybuf*`), which LibreLane's cell-exclusion variables take.
    Objects cover the dict-valued variables such as KLAYOUT_DRC_DEFINES. Strings cannot hold ':' or '/', so
    `dir::` and `expr::` references and absolute paths stay out, at any depth.
    """
    def ok(v: Any) -> bool:
        if isinstance(v, bool) or v is None:
            return True
        if isinstance(v, (int, float)):
            return math.isfinite(v)
        if isinstance(v, dict):
            return all(isinstance(k, str) and _STR.match(k) is not None and ok(x) for k, x in v.items())
        if isinstance(v, list):
            return all(ok(x) for x in v)
        return isinstance(v, str) and _STR.match(v) is not None

    if not isinstance(asic, dict):
        raise ToolError("fpga.json: asic must be an object of LibreLane variables, e.g. {\"FP_CORE_UTIL\": 30}")
    for k, v in asic.items():
        if not _KEY.match(k):
            raise ToolError(f"fpga.json: asic key {k!r} must be a LibreLane variable name such as FP_CORE_UTIL")
        if k in RESERVED:
            raise ToolError(f"fpga.json: asic key {k} is set from the rest of fpga.json "
                            "(top, sources, include_dirs, defines, generics, constraints, clock_mhz).")
        if not ok(v):
            raise ToolError(f"fpga.json: asic value for {k} must be a number, true/false, null, a word "
                            "(letters, digits, _ . - or a * glob), a list, or an object of those.")


def validate_macros(macros: Any) -> None:
    """The `macros` object: {macro name: {"instances": {instance: {"location": [x, y], "orientation": "N"}}}}."""
    def bad(msg: str) -> None:
        raise ToolError(f"fpga.json: macros: {msg}")

    if not isinstance(macros, dict):
        bad('must be an object like {"sky130_sram_1kbyte_1rw1r_32x256_8": {"instances": {"u_ram": {"location": [100, 100]}}}}')
    for name, m in macros.items():
        if name not in SRAM_MACROS:
            bad(f"unknown macro {name!r}; known: {sorted(SRAM_MACROS)}")
        if not isinstance(m, dict) or set(m) != {"instances"} or not isinstance(m["instances"], dict) or not m["instances"]:
            bad(f'{name} must be {{"instances": {{<instance name>: {{...}}}}}} with at least one instance')
        for inst, i in m["instances"].items():
            if not _IDENT.match(inst):
                bad(f"instance name {inst!r} must be the instance's name in the RTL (letters, digits, _ and . for hierarchy)")
            if not isinstance(i, dict) or not set(i) <= {"location", "orientation"}:
                bad(f'{inst} takes only "location" ([x, y] in um) and "orientation" ({", ".join(ORIENTATIONS)})')
            loc = i.get("location")
            if loc is not None and not (isinstance(loc, list) and len(loc) == 2 and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 20000 for v in loc)):
                bad(f"{inst}: location must be [x, y] in um, 0..20000")
            if i.get("orientation", "N") not in ORIENTATIONS:
                bad(f"{inst}: orientation must be one of {list(ORIENTATIONS)}")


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


def pdk_path(pdk: str) -> Path | None:
    """The installed PDK's directory (<root>/.../<pdk>), from PDK_ROOT or ~/.ciel."""
    root = Path(os.environ.get("PDK_ROOT") or "~/.ciel").expanduser()
    return next(iter(sorted(t.parent for t in root.glob(f"**/{pdk}/libs.tech"))), None) if root.is_dir() else None


def pdk_installed(pdk: str) -> bool:
    return pdk_path(pdk) is not None


def macro_dir(pdk: str = "sky130A") -> Path:
    root = pdk_path(pdk)
    if not root or not (root / "libs.ref" / "sky130_sram_macros").is_dir():
        raise ToolError(f"The {pdk} PDK with its SRAM macros is not installed: the first LibreLane build downloads it "
                        "(to ~/.ciel, or PDK_ROOT).")
    return root / "libs.ref" / "sky130_sram_macros"


def macro_size(name: str, pdk: str = "sky130A") -> tuple[float, float]:
    """Width and height in um, from the macro's LEF."""
    m = re.search(r"^\s*SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", (macro_dir(pdk) / "lef" / f"{name}.lef").read_text(), re.M)
    if not m:
        raise ToolError(f"No SIZE in the LEF of macro {name}.")
    return float(m[1]), float(m[2])


_MEM_DECL = re.compile(r"^reg \[DATA_WIDTH-1:0\]\s+mem \[0:RAM_DEPTH-1\];\n", re.M)


def fix_model_order(text: str) -> str:
    """OpenRAM's model reads `mem` in $display before declaring it, which Icarus Verilog rejects: declare it first."""
    m = _MEM_DECL.search(text)
    first = text.find("  // All inputs are registers")
    if not m or first < 0 or m.start() < first:
        return text
    return text[:first] + m[0] + text[first:m.start()] + text[m.end():]


def sim_models(p: Project) -> list[Path]:
    """The behavioural Verilog models of the project's macros (in build/macro_models), for check_syntax and simulate."""
    if not p.cfg["macros"]:
        return []
    out = []
    for n in p.cfg["macros"]:
        f = p.build / "macro_models" / f"{n}.v"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(fix_model_order((macro_dir(p.cfg["part"] or "sky130A") / "verilog" / f"{n}.v").read_text()))
        out.append(f)
    return out


# ---------------------------------------------------------------- gate-level simulation
GATE_LEVELS = ("", "functional", "timing")
_CORNER = re.compile(r"^(min|nom|max)_(tt|ss|ff)_[0-9n]+C_[0-9]v[0-9]+$")
EXAMPLE_CORNER = "nom_tt_025C_1v80"


def find_dut(p: Project, sim_top: str, testbench: list[Path]) -> str:
    """Hierarchical path of the design's instance in the testbench: <sim_top>.<instance>, from `top inst (...)`."""
    top = p.cfg["top"]
    for f in testbench:
        text = re.sub(r"//.*", "", f.read_text(errors="replace"))
        m = re.search(rf"^\s*{re.escape(top)}\s*(?:#\s*\([^;]*?\)\s*)?(\w+)\s*\(", text, re.M | re.S)
        if m:
            return f"{sim_top}.{m[1]}"
    raise ToolError(f"No instance of module {top} found in the testbench files; pass dut_path (e.g. 'tb.dut') for a "
                    "timing simulation.")


def _drop_groups(text: str, start: str) -> str:
    """`text` without every balanced (...) group that starts with the regex `start`."""
    out, i = [], 0
    for m in re.finditer(start, text):
        if m.start() < i:
            continue
        depth, j = 0, m.start()
        while j < len(text):
            depth += (text[j] == "(") - (text[j] == ")")
            j += 1
            if depth == 0:
                break
        out.append(text[i:m.start()])
        i = j
    out.append(text[i:])
    return "".join(out)


def simplify_sdf(text: str, macros: dict[str, tuple[str, ...]] | None = None) -> str:
    """OpenSTA's SDF without what Icarus's $sdf_annotate rejects: the "(VOLTAGE 1.800::1.800)" style header lines (metadata),
    the TIMINGCHECK sections (setup / hold checks, which Icarus does not implement: STA covers them) and, for macros
    ({macro: instances}), their cell delays and the net delays to their pins (the behavioural models have vector ports it
    cannot match, and their own delay parameter)."""
    text = re.sub(r"^\s*\((?:VOLTAGE|PROCESS|TEMPERATURE)\b.*\n", "", text, flags=re.M)
    text = _drop_groups(text, r"\(TIMINGCHECK\b")
    for name, instances in (macros or {}).items():
        text = _drop_groups(text, rf'\(CELL\s*\(CELLTYPE "{re.escape(name)}"\)')
        inst = "|".join(re.escape(i) for i in instances)
        text = re.sub(rf"^\s*\(INTERCONNECT\s+(?:(?:{inst})\.\S+\s+\S+|\S+\s+(?:{inst})\.\S+)\s.*\n", "", text, flags=re.M)
    return text


def gate_sim_steps(p: Project, ss: SourceSet, sim_top: str, sim_dir: Path, mode: str, corner: str = "",
                   dut_path: str = "") -> list[Step]:
    """iverilog -> vvp on the routed netlist (final/nl) with the PDK's standard cell models and the project's testbench.
    'functional' = zero delay; 'timing' = the netlist's SDF for `corner` annotated onto it (needs -gspecify)."""
    from .oss import _iverilog_flags

    if mode not in GATE_LEVELS[1:]:
        raise ToolError("gate_level must be '' (RTL), 'functional' or 'timing'.")
    top = p.cfg["top"]
    final = run_dir(p) / "final"
    netlist = final / "nl" / f"{top}.nl.v"
    if not netlist.is_file():
        raise ToolError(f"{p.rel(netlist)} does not exist: run build(until='impl') or 'bitstream' first.")
    pdk = PDKS[parse_part(p.cfg["part"])]
    root = pdk_path(p.cfg["part"])
    models = [root / "libs.ref" / pdk.scl / "verilog" / n for n in ("primitives.v", f"{pdk.scl}.v")] if root else []
    if not models or not all(m.is_file() for m in models):
        raise ToolError(f"The {p.cfg['part']} standard cell Verilog models were not found in the PDK.")
    corner = corner or pdk.corner
    design = set(p.design_files().ordered)
    testbench = [f for f in ss.ordered if f not in design]
    flags = _iverilog_flags(p, ss)
    tops = ["-s", sim_top]
    if mode == "functional":
        flags += ["-DFUNCTIONAL", "-DUNIT_DELAY=#0"]
    else:
        if not _CORNER.match(corner):
            raise ToolError(f"sdf_corner must look like {EXAMPLE_CORNER} (min|nom|max _ tt|ss|ff _ ...).")
        sdf = final / "sdf" / corner / f"{top}__{corner}.sdf"
        if not sdf.is_file():
            have = sorted(d.name for d in (final / "sdf").glob("*")) if (final / "sdf").is_dir() else []
            raise ToolError(f"No SDF for corner {corner} ({p.rel(sdf)}); available: {have}. Run build(until='impl') first.")
        dut = dut_path or find_dut(p, sim_top, testbench)
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_$.]*", dut):
            raise ToolError("dut_path must be a hierarchical name like tb.dut")
        local = sim_dir / sdf.name
        local.write_text(simplify_sdf(sdf.read_text(), {n: tuple(m["instances"]) for n, m in p.cfg["macros"].items()}))
        ann = sim_dir / "kiln_sdf.v"
        ann.write_text(f'module kiln_sdf;\n  initial $sdf_annotate("{local}", {dut});\nendmodule\n')
        flags += ["-gspecify", "-ginterconnect"]
        tops += ["-s", "kiln_sdf"]
        testbench.append(ann)
    # The gf180 cell models have no `timescale, so compiled first they would take Icarus's default of 1 s per delay unit and
    # nothing the SDF says could apply; the sky130 ones declare theirs. A directive carries over to the files after it.
    scale = sim_dir / "kiln_timescale.v"
    scale.write_text("`timescale 1ns/1ps\n")
    files = [scale, *models, netlist, *sim_models(p), *testbench]
    comp = ["iverilog", "-g2012", *tops, *flags, "-o", "sim.vvp", *map(str, files)]
    return wrap([Step("iverilog", comp, sim_dir), Step("vvp", ["vvp", "-n", "sim.vvp"], sim_dir)])


# ---------------------------------------------------------------- build
def run_dir(p: Project) -> Path:
    return p.build / "librelane" / "runs" / RUN_TAG


# OpenRAM characterised the address and write-mask pins of its sky130 SRAMs for input slews up to 0.04 ns, and sets that
# as their max_transition; the flow cannot drive pins that fast (RSZ-0090). The timing tables are flat beyond it.
_SLEW = re.compile(r"(max_transition\s*:\s*)0\.04(\s*;)")
RELAXED_MAX_TRANSITION = 0.5


def relax_macro_lib(text: str) -> str:
    return _SLEW.sub(rf"\g<1>{RELAXED_MAX_TRANSITION}\g<2>", text)


def macro_layout(p: Project) -> tuple[list[tuple[str, str, float, float, float, float]], tuple[float, float]]:
    """(macro, instance, x, y, w, h) for every instance, and the default die size. An instance without a location goes in a
    row along the bottom edge; the die leaves MACRO_LOGIC_BAND_UM above the macros for the design's logic."""
    pdk = p.cfg["part"]
    rects: list[tuple[str, str, float, float, float, float]] = []
    x = float(MACRO_MARGIN_UM)
    for name, m in p.cfg["macros"].items():
        w, h = macro_size(name, pdk)
        for inst, i in m["instances"].items():
            if "location" in i:
                lx, ly = (float(v) for v in i["location"])
            else:
                lx, ly, x = x, float(MACRO_MARGIN_UM), x + w + MACRO_MARGIN_UM
            rects.append((name, inst, lx, ly, w, h))
    die_w = max(r[2] + r[4] for r in rects) + MACRO_MARGIN_UM
    die_h = max(r[3] + r[5] for r in rects) + MACRO_MARGIN_UM + MACRO_LOGIC_BAND_UM
    return rects, (round(max(die_w, 400.0), 2), round(die_h, 2))


def macro_config(p: Project, work: Path) -> dict[str, Any]:
    """LibreLane's MACROS, DIE_AREA and power connections for the project's macros; the libs are patched copies in `work`."""
    pdk = p.cfg["part"]
    d = macro_dir(pdk)
    rects, (die_w, die_h) = macro_layout(p)
    macros: dict[str, Any] = {}
    for name, m in p.cfg["macros"].items():
        lib = work / "macros" / f"{name}.lib"
        lib.parent.mkdir(parents=True, exist_ok=True)
        lib.write_text(relax_macro_lib((d / "lib" / f"{name}_TT_1p8V_25C.lib").read_text()))
        insts = {r[1]: {"location": [r[2], r[3]], "orientation": m["instances"][r[1]].get("orientation", "N")}
                 for r in rects if r[0] == name}
        macros[name] = {"instances": insts, "gds": [str(d / "gds" / f"{name}.gds")], "lef": [str(d / "lef" / f"{name}.lef")],
                        "vh": [str(d / "verilog" / f"{name}.v")], "spice": [str(d / "spice" / f"{name}.spice")],
                        "lib": {"*": [str(lib)]}}      # only a TT 1.8 V 25 C library exists: all corners use it
    return {"MACROS": macros, "FP_SIZING": "absolute", "DIE_AREA": [0, 0, die_w, die_h],
            "PDN_MACRO_CONNECTIONS": [f"{r[1]} VPWR VGND vccd1 vssd1" for r in rects]}


def config_json(p: Project, ss: SourceSet, constraint_files: list[Path], work: Path | None = None) -> dict[str, Any]:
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
    if c["macros"]:
        cfg.update(macro_config(p, work or p.build / "librelane"))
        # Magic cannot read the OpenRAM GDS (foreign layers: its GDS has 13 top cells, and its DRC reports millions of
        # errors inside the SRAM), so the flow ends at KLayout's stream-out and render instead of Magic / KLayout DRC and
        # LVS. KLayout's own DRC is off for a different reason: the sky130A deck has an `sram_exclude` option, but
        # LibreLane 3.0.17 does not forward it, so the run would report the SRAM's internals as violations. LVS compares
        # against the SPICE that Magic extracts, which is the same layout Magic cannot read. Both can be forced back on
        # with `asic`: {"RUN_KLAYOUT_DRC": true} / {"RUN_LVS": true} — the report will say what it finds.
        cfg.update(RUN_MAGIC_STREAMOUT=False, RUN_MAGIC_WRITE_LEF=False, RUN_MAGIC_DRC=False,
                   RUN_KLAYOUT_DRC=False, RUN_KLAYOUT_XOR=False, RUN_LVS=False)
    return {**cfg, **c["asic"]}


def _check_inputs(p: Project, ss: SourceSet, until: str, constraint_files: list[Path]) -> str:
    """The checks every LibreLane run needs; returns the PDK."""
    c = p.cfg
    if until not in STAGES:
        raise ToolError(f"until must be one of {list(STAGES)}")
    if c["out_of_context"]:
        raise ToolError("out_of_context is a Vivado option; LibreLane places every port as a pin.")
    if ss.by_kind.get("vhdl"):
        raise ToolError("The asic flow takes Verilog / SystemVerilog only.")
    if not c["part"]:
        raise ToolError(f'Set "part" in fpga.json first: one of {list(PDKS)} (see list_parts).')
    pdk = parse_part(c["part"])
    if not ss:
        raise ToolError(f"No HDL sources matched {c['sources']}. Write files with write_file or fix 'sources' in fpga.json.")
    if len(constraint_files) > 1:
        raise ToolError("The asic flow takes one .sdc constraint file; merge them.")
    for f in [*ss.ordered, *ss.include_dirs, *constraint_files]:
        if re.search(r"[\s#'\"]", str(f)):
            raise ToolError(f"Path {str(f)!r} contains a space or one of # ' \", which LibreLane's scripts cannot take. "
                            "Rename the file or directory.")
    return pdk


def resume_point(work: Path) -> str | None:
    """The step id to hand LibreLane's `--from`, read from the run's own flow log.

    LibreLane executes every step unless `--from` names one: an existing run directory only supplies the
    starting state, so `--overwrite` off is not enough to resume and the id has to come from somewhere.
    The flow log has it — each step logs `Running '<id>' at 'runs/run/<NN>-<slug>'` — and the last started
    step whose directory has no state_out.json is the one that did not finish.

    Two things the log alone gets wrong. A composite step logs its substeps too, as
    `runs/run/<NN>-<slug>/<M>-<subslug>`, and only the parent's id is a legal `--from` target: a substep
    id is not in the flow's step list, so it is skipped and the parent is returned. And a line can outlive
    its directory (someone cleaned the run up by hand), which would look like an unfinished step: a line
    whose top-level directory is missing is skipped as well. If every started step finished, the last
    top-level one is returned and simply re-run: one step is cheap next to re-running the flow, and the
    alternative is guessing the next step's id.
    """
    log = work / "runs" / RUN_TAG / "flow.log"
    if not log.is_file():
        return None
    started = re.findall(r"^Running '([^']+)' at '([^']+)'", log.read_text(errors="replace"), re.M)
    fallback: str | None = None
    for step_id, rel in reversed(started):
        if len(Path(rel).parts) > 3:                  # runs/run/<NN>-slug/<M>-subslug: a substep
            continue
        d = work / rel
        if not d.is_dir():                            # a log line whose directory was removed
            continue
        if fallback is None:
            fallback = step_id
        if not (d / "state_out.json").is_file():
            return step_id
    return fallback


def _step_dirs(work: Path, step_id: str) -> list[tuple[int, Path]]:
    """(ordinal, directory) for each top-level run of `step_id`, oldest first.

    A step can run more than once: a resume, or a `from_step` re-run, writes a new directory at
    max(existing ordinal)+1, and the flow log keeps a line for each.
    """
    log = work / "runs" / RUN_TAG / "flow.log"
    if not log.is_file():
        return []
    out = []
    for m in re.finditer(r"^Running '([^']+)' at '([^']+)'", log.read_text(errors="replace"), re.M):
        step, rel = m.group(1), m.group(2)
        parts = Path(rel).parts
        if step != step_id or len(parts) > 3:          # substeps share their parent's id space
            continue
        try:
            out.append((int(parts[-1].split("-", 1)[0]), work / rel))
        except ValueError:
            pass
    return sorted(out)


def step_state_before(work: Path, step_id: str) -> Path | None:
    """The state a named step ran with, from its newest directory that recorded one.

    `--from X` alone is not enough on a *finished* run: LibreLane's get_latest_file picks the newest
    state_out.json by mtime, which on a complete run is the final state, so DRT would re-run on a routed,
    filled ODB and fail placement with no legal site left for its diodes. The state X needs is the one X
    started with, which is what X's own step directory records in state_in.json.

    The newest such directory, not the first: when the run was restarted from an earlier step with a changed
    setting, X ran again on a different state, and the older directory still holds the state from before that
    change. Handing the old one over would silently undo it.
    """
    for _, d in reversed(_step_dirs(work, step_id)):
        state = d / "state_in.json"
        if state.is_file():
            return state
    return None


def stale_steps(work: Path, step_id: str) -> list[Path]:
    """Step directories a re-run from `step_id` makes stale: those after its newest run, plus final/.

    LibreLane numbers a re-run from max(existing ordinal)+1, so `--from` on a finished run writes 77-… beside
    37-…76 and leaves the old `final/` in place. That doubles the disk, makes the report lookups ambiguous
    (the lowest ordinal is the old run), and lets a partial re-run report the previous run's signoff. The
    directories are removed once the state to resume from has been copied out.

    The cut is the newest run of the step, matching `step_state_before`: cutting at the first one would delete
    the state that the newest restart produced and hand over the stale one instead.
    """
    dirs = _step_dirs(work, step_id)
    if not dirs:
        return []
    cut = None
    for ordinal, d in reversed(dirs):
        if (d / "state_in.json").is_file():
            cut = ordinal
            break
    if cut is None:
        cut = dirs[-1][0]                             # no state recorded: cut after the newest run anyway
    run = work / "runs" / RUN_TAG
    out = []
    for d in run.iterdir():
        if not d.is_dir() or not d.name[:1].isdigit():
            continue
        try:
            n = int(d.name.split("-", 1)[0])
        except ValueError:
            continue
        if n > cut:
            out.append(d)
    final = run / "final"
    if final.is_dir():
        out.append(final)
    return sorted(out)


def _run_step(p: Project, ss: SourceSet, until: str, constraint_files: list[Path], work: Path, pdk: str, name: str = "librelane",
              ignore_failure: bool = False, resume: bool = False, from_step: str = "") -> Step:
    """Write `work`/config.json and the LibreLane command that runs it in `work` (its run is work/runs/run).

    With `resume` the existing run is kept, `--overwrite` is left out and `--from` names the step that did
    not finish, so LibreLane continues there instead of re-executing the flow on top of its own state.
    `from_step` names that step explicitly, for re-running one step of a finished run with a changed setting
    (say detailed routing with a higher antenna-repair cap) without paying for the whole flow again. Either
    way the step's own state_in.json is passed as `--with-initial-state`: on a finished run LibreLane would
    otherwise load the final state and re-run the step on an already-routed ODB.
    """
    if not resume and not from_step:
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    frm = from_step or (resume_point(work) if resume else "")
    state = step_state_before(work, frm) if frm else None
    if from_step and state:
        # keep the state after its directory goes, so the re-run has one unambiguous starting point
        kept = work / "from-state.json"
        shutil.copyfile(state, kept)
        state = kept
        for d in stale_steps(work, from_step):
            shutil.rmtree(d, ignore_errors=True)
    config = work / "config.json"
    config.write_text(json.dumps(config_json(p, ss, constraint_files, work), indent=2) + "\n")
    argv = ["librelane", str(config), "--pdk", pdk, "--run-tag", RUN_TAG, "--hide-progress-bar",
            "--log-level", "VERBOSE", "--jobs", str(p.cfg["jobs"])]
    if frm:
        argv += ["--from", frm]
        if state:
            argv += ["--with-initial-state", str(state)]
    elif not resume and not from_step:
        argv.insert(4, "--overwrite")
    to = "KLayout.Render" if until == "bitstream" and p.cfg["macros"] else _TO[until]
    if to:
        argv += ["--to", to]
    return Step(name, in_env(argv), work, ignore_failure)


def build_steps(p: Project, ss: SourceSet, until: str, constraint_files: list[Path], resume: bool = False,
                from_step: str = "") -> list[Step]:
    """One LibreLane run, as far as `until` says. Writes build/librelane/config.json; cwd is build/librelane."""
    pdk = _check_inputs(p, ss, until, constraint_files)
    return [_run_step(p, ss, until, constraint_files, p.build / "librelane", pdk, resume=resume, from_step=from_step)]


SIGNOFF_FROM = "KLayout.XOR"      # the first check after streamout: XOR, Magic / KLayout DRC, LVS, report


def final_state(work: Path) -> Path | None:
    """The state the flow finished with: state_out.json of the highest-numbered step that wrote one.

    LibreLane does not write one in final/ — that directory holds the artifacts (gds, def, lef, lib) — so the
    last completed step is where the state lives.
    """
    run = work / "runs" / RUN_TAG
    if not run.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for d in run.iterdir():
        if not d.is_dir() or not d.name[:1].isdigit():
            continue
        state = d / "state_out.json"
        if not state.is_file():
            continue
        try:
            n = int(d.name.split("-", 1)[0])
        except ValueError:
            continue
        if best is None or n > best[0]:
            best = (n, state)
    return best[1] if best else None


def signoff_steps(p: Project, ss: SourceSet, constraint_files: list[Path]) -> list[Step]:
    """One LibreLane run over the checks only, from the finished run's own final state.

    A run that dies in Magic DRC or Netgen LVS has a finished, hashed GDS and no signoff. Re-running the whole
    flow for that costs hours; the checks take minutes, and the state they need is the last one the flow wrote,
    which already names the streamed-out layout.
    """
    work = p.build / "librelane"
    state = final_state(work)
    if state is None or not any((run_dir(p) / "final" / "gds").glob("*.gds")):
        raise ToolError("This project has no finished layout (no GDS in final/gds): "
                        "build(until='bitstream') first, so there is something to check.")
    pdk = _check_inputs(p, ss, "bitstream", constraint_files)
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.json"
    config.write_text(json.dumps(config_json(p, ss, constraint_files, work), indent=2) + "\n")
    argv = ["librelane", str(config), "--pdk", pdk, "--run-tag", RUN_TAG, "--hide-progress-bar",
            "--log-level", "VERBOSE", "--jobs", str(p.cfg["jobs"]),
            "--from", SIGNOFF_FROM, "--with-initial-state", str(state)]
    return [Step("librelane", in_env(argv), work)]


# ---------------------------------------------------------------- sweeps
MAX_SWEEP = 8
SWEEP_STAGES = ("impl", "bitstream")


def sweep_dir(p: Project, i: int) -> Path:
    return p.build / "sweep" / str(i)


def sweep_project(p: Project, variable: str, value: Any) -> Project:
    """A copy of the project with one value changed: `clock_mhz`, or a LibreLane variable of the `asic` object."""
    from .config import validate

    cfg = {**p.cfg}
    if variable == "clock_mhz":
        cfg["clock_mhz"] = value
    else:
        cfg["asic"] = {**cfg["asic"], variable: value}
    validate(cfg)
    return Project(p.root, cfg)


def sweep_steps(p: Project, ss: SourceSet, until: str, constraint_files: list[Path], variable: str, values: list[Any]) -> list[Step]:
    """One LibreLane run per value, each in build/sweep/<i>/, one after the other; a failing point does not stop the rest."""
    if until not in SWEEP_STAGES:
        raise ToolError(f"until must be one of {list(SWEEP_STAGES)}: a sweep compares timing, which needs place and route.")
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_SWEEP:
        raise ToolError(f"values must be a list of 1 to {MAX_SWEEP} numbers.")
    if not (variable == "clock_mhz" or _KEY.match(variable or "")):
        raise ToolError("variable must be 'clock_mhz' or a LibreLane variable name such as FP_CORE_UTIL.")
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ToolError(f"sweep values must be positive numbers; got {v!r}.")
    if len(set(values)) != len(values):
        raise ToolError("sweep values must be distinct: a repeated value runs the same flow twice.")
    if variable != "clock_mhz":
        validate_overrides({variable: values[0]})        # reserved names and key syntax
    pdk = _check_inputs(p, ss, until, constraint_files)
    shutil.rmtree(p.build / "sweep", ignore_errors=True)
    return [_run_step(sweep_project(p, variable, v), ss, until, constraint_files, sweep_dir(p, i), pdk, f"point{i}", True)
            for i, v in enumerate(values)]


def sweep_results(p: Project, variable: str, values: list[Any], until: str) -> dict[str, Any]:
    """Per-point results of a finished sweep and the best passing point: for clock_mhz the fastest clock, for any other
    variable the smallest die. A point passes when it reached `until` and met timing."""
    points = []
    for i, v in enumerate(values):
        rd = sweep_dir(p, i) / "runs" / RUN_TAG
        done = until in stages_completed(sweep_project(p, variable, v), rd)
        pt: dict[str, Any] = {"value": v, "reached": done}
        if done:
            r = results(sweep_project(p, variable, v), rd)
            t = r.get("timing") or {}
            pt.update(timing_met=t.get("timing_met"), wns_ns=t.get("wns_ns"), whs_ns=t.get("whs_ns"),
                      die_area_um2=r["area"].get("die_area_um2"), cell_area_um2=r["area"].get("cell_area_um2"),
                      utilization_pct=r["area"].get("utilization_pct"), power_w=(r.get("power") or {}).get("total_w"))
            sign = r.get("signoff", {}).get("manufacturability")
            if sign:
                pt["signoff"] = sign
                if any(x != "Passed" for x in sign.values()):
                    pt["signoff_failed"] = True
        else:
            err = (rd / "error.log")
            pt["error"] = " ".join(_text(err).split())[:300] or "The run did not finish (see build/sweep/%d)." % i
        pt["passes"] = bool(done and pt.get("timing_met") and not pt.get("signoff_failed"))
        points.append(pt)
    passing = [pt for pt in points if pt["passes"]]
    if variable == "clock_mhz":
        best = max(passing, key=lambda pt: pt["value"], default=None)
        rule = "the highest clock_mhz that met timing"
    else:
        best = min(passing, key=lambda pt: pt["die_area_um2"] or float("inf"), default=None)
        rule = "the smallest die that met timing"
    return {"variable": variable, "points": points, "best": best, "best_is": rule,
            "dir": p.rel(p.build / "sweep")}


def stages_completed(p: Project, rd: Path | None = None) -> list[str]:
    """Stages whose last step wrote its state: read from the run directory (`rd`, default the build's), so it is
    right after a failure too."""
    rd = rd or run_dir(p)

    def done(pattern: str) -> bool:
        return any((d / "state_out.json").is_file() for d in rd.glob(pattern))

    last = "*-klayout-render" if p.cfg["macros"] else "*-misc-reportmanufacturability"
    marks = {"rtl": "*-checker-linterrors", "synth": "*-checker-netlistassignstatements",
             "cts": "*-openroad-stamidpnr-1", "impl": "*-openroad-stapostpnr", "bitstream": last}
    out: list[str] = []
    for stage in ("rtl", "synth"):
        if not done(marks[stage]):
            return out
        out.append(stage)
    if done(marks["cts"]):           # a stop of its own; runs that skip CTS simply do not report it
        out.append("cts")
    for stage in ("impl", "bitstream"):
        if not done(marks[stage]):
            return out
        out.append(stage)
    return out


def artifacts(p: Project) -> list[str]:
    final = run_dir(p) / "final"
    pats = ("gds/*.gds", "klayout_gds/*.gds", "lef/*.lef", "def/*.def", "pnl/*.v", "nl/*.v", "sdc/*.sdc", "spice/*.spice", "render/*.png", "metrics.json")
    return sorted(p.rel(f) for pat in pats for f in final.glob(pat))


# ---------------------------------------------------------------- log messages
# Verilator "%Error: f.v:9:31: msg", "%Warning-UNUSEDSIGNAL: f.v:3:5: msg"; yosys / iverilog "f.v:2: ERROR: msg"
_VERILATOR = re.compile(r"^%(?P<sev>Error|Warning)(?:-(?P<id>[A-Z0-9_]+))?: (?P<file>[^\s:][^:]*?):(?P<line>\d+):(?:\d+:)? (?P<msg>.*)$")
_YOSYS = re.compile(r"^(?:(?P<file>[^\s:][^:]*?):(?P<line>\d+): )?(?P<sev>ERROR|Warning|WARNING|error|warning|sorry): (?P<msg>.*)$")
# LibreLane's own console: "[22:29:12] ERROR    message        checker.py:127" and 20-space continuation lines
_LL = re.compile(r"^\[\d\d:\d\d:\d\d\] (?P<sev>ERROR|CRITICAL)\s+(?P<msg>.*?)(?:\s+\S+\.py:\d+)?\s*$")
TIMING_FAIL = re.compile(r"(Setup|Hold) violations found")
# Icarus on the standard cell models with specify blocks: thousands of lines about timing checks it does not implement
_SIM_NOISE = ("Choosing typ expression", "Timing checks are not supported", "Delayed reference and data",
              "ifnone with an edge-sensitive path")        # gf180 models: Icarus skips those arcs and goes on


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
        if any(n in line for n in _SIM_NOISE):
            continue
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
def read_metrics(p: Project, rd: Path | None = None) -> dict[str, Any] | None:
    """final/metrics.json, or the metrics of the last step that finished when the flow stopped before the end."""
    rd = rd or run_dir(p)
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
                    "sequential_cells": "design__instance__count__class:sequential_cell",
                    "macros": "design__instance__count__macros", "macro_area_um2": "design__instance__area__macros"})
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


def _post_pnr_dir(p: Project, rd: Path | None = None) -> Path | None:
    # the highest ordinal is the newest run: a `from_step` re-run writes its steps after the old ones
    dirs = sorted((rd or run_dir(p)).glob("*-openroad-stapostpnr"))
    return dirs[-1] if dirs else None


def read_power(p: Project, rd: Path | None = None) -> dict[str, Any] | None:
    d = _post_pnr_dir(p, rd)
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
    return {"corner": head, **corners[head], "total_w_by_corner": {c: v["total_w"] for c, v in corners.items()},
            "corners": corners}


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


def _manufacturability(p: Project, rd: Path | None = None) -> dict[str, str] | None:
    f = next(iter((rd or run_dir(p)).glob("*-misc-reportmanufacturability/manufacturability.rpt")), None)
    return parse_manufacturability(f.read_text(errors="replace")) if f else None


def _clock_period(p: Project, rd: Path | None = None) -> float | None:
    try:
        return json.loads(((rd or run_dir(p)) / "resolved.json").read_text()).get("CLOCK_PERIOD")
    except (OSError, json.JSONDecodeError):
        return None


def _stopped_at_cts(p: Project, rd: Path | None = None) -> bool:
    """True when the last step that finished is the STA after CTS: a cts stop, not a later failure."""
    rd = rd or run_dir(p)
    cts = sorted(rd.glob("*-openroad-stamidpnr-1"))
    if not cts or not (cts[0] / "state_out.json").is_file():
        return False

    def num(d: Path) -> int:
        head = d.name.split("-")[0]
        return int(head) if head.isdigit() else -1

    last = num(cts[0])
    return not any(num(d) > last and (d / "state_out.json").is_file() for d in rd.iterdir() if d.is_dir())


def results(p: Project, rd: Path | None = None, until: str | None = None) -> dict[str, Any]:
    """Headline numbers of the last build (or of the run in `rd`), shaped like the other toolchains' `results`: area,
    timing, power (after `impl`) and signoff (DRC, LVS, antenna: after the full flow).

    `until` is the stage the caller asked for: post-CTS timing is reported only for a run that was meant to stop
    there, so a build that failed after CTS does not present mid-flow timing as its result."""
    m = read_metrics(p, rd)
    if not m:
        return {}
    out: dict[str, Any] = {"area": parse_area(m)}
    stages = stages_completed(p, rd)
    # A cts stop has the post-CTS timing report and nothing else: worth reporting, but labelled so nobody
    # reads it as post-route signoff. Power comes from the post-route STA, so it is absent here.
    if "impl" in stages:
        timing_stage = "route"
    elif "cts" in stages and (until == "cts" or (until is None and _stopped_at_cts(p, rd))):
        timing_stage = "cts"
    else:
        timing_stage = None
    if timing_stage is None:      # a flow that stopped earlier has only mid-flow estimates: no verdict
        return out
    t = parse_timing(m, _clock_period(p, rd))
    if t:
        t["stage"] = timing_stage
        if not p.cfg["clock_mhz"] and not p.constraint_files()[0] and not p.cfg["asic"].get("CLOCK_PERIOD"):
            t["note"] = ("No clock_mhz and no .sdc: LibreLane's default 10 ns clock on port clk was used. "
                         "Set clock_mhz in fpga.json (and CLOCK_PORT in `asic` if the clock is not named clk).")
        out["timing"] = t
    power = read_power(p, rd)
    if power:
        out["power"] = power
    sign = parse_signoff(m, _manufacturability(p, rd))
    notes = []
    if not PDKS[parse_part(p.cfg["part"])].klayout_drc:
        notes.append(f"KLayout DRC has no rule deck for {p.cfg['part']} in LibreLane: DRC is Magic's only.")
    if p.cfg["macros"]:
        notes.append("DRC (Magic, KLayout) and LVS (Netgen) are not run for designs with macros: Magic cannot read the "
                     "SRAM macros' GDS. route_drc_errors and the antenna, slew, cap and fanout counts come from OpenROAD; "
                     "the macros themselves are the PDK's, not checked here.")
    if notes:
        sign["not_run"] = " ".join(notes)
    if p.cfg["macros"]:
        out["macros"] = {"instances": [{"macro": n, "instance": i, "x_um": x, "y_um": y, "width_um": w, "height_um": h}
                                       for n, i, x, y, w, h in macro_layout(p)[0]],
                         "note": ("The macros have timing libraries for the tt 1.8 V 25 C corner only, used for all 9 corners, "
                                  "and their pin max_transition (0.04 ns) is relaxed to 0.5 ns so the resizer can run.")}
    if sign:
        out["signoff"] = sign
    return out


# ---------------------------------------------------------------- violation details
MAX_RULES = 10
MAX_BOXES = 5
_MAGIC_SPLIT = "-" * 40
_MAGIC_RULE_ID = re.compile(r"\(([^()]*)\)\s*$")
_LVS_LINE = re.compile(r"do not match|[Mm]ismatch|no matching|not match|Property errors|pin lists .* altered|Failed pin matching|port errors|"
                       r"Final result|Netlists match|Circuits match", re.I)


def parse_magic_drc(text: str) -> list[dict[str, Any]]:
    """Magic's drc report (header, then `----` / rule / `----` / one 'llx lly urx ury' line per violation, repeated):
    [{rule, description, count, boxes_um: [[llx, lly, urx, ury], ...first MAX_BOXES]}], most violations first."""
    rules: dict[str, dict[str, Any]] = {}
    state, cur = "header", None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or "[INFO]" in line:
            continue
        if _MAGIC_SPLIT in line:
            state = "data" if state == "rule" else "rule"
            continue
        if state == "rule":
            m = _MAGIC_RULE_ID.search(line)
            cur = rules.setdefault(line, {"rule": m[1] if m else line, "description": line, "count": 0, "boxes_um": []})
        elif state == "data" and cur is not None:
            try:
                box = [float(x[:-2] if x.endswith("um") else x) for x in line.split()]
            except ValueError:
                continue
            if len(box) == 4:
                cur["count"] += 1
                if len(cur["boxes_um"]) < MAX_BOXES:
                    cur["boxes_um"].append(box)
    return sorted(rules.values(), key=lambda r: -r["count"])


def parse_antenna_rpt(text: str) -> list[dict[str, Any]]:
    """OpenROAD's antenna report: one entry per VIOLATED check, worst partial/required ratio first."""
    pats = {"net": r"\s*Net:\s*(\S+)", "pin": r"\s*Pin:\s*(\S+)", "layer": r"\s*Layer:\s*(\S+)",
            "required": r"\s*Required ratio:\s+([\d.]+)", "partial": r"\s*Partial area ratio:\s+([\d.]+)"}
    cur: dict[str, str] = {}
    out = []
    for line in text.splitlines():
        for k, rx in pats.items():
            m = re.match(rx, line)
            if m:
                cur[k] = m[1]
        if "VIOLATED" in line and {"net", "required", "partial"} <= set(cur):
            req, par = float(cur["required"]), float(cur["partial"])
            out.append({"net": cur["net"], "pin": cur.get("pin"), "layer": cur.get("layer"), "required_ratio": req,
                        "partial_ratio": par, "ratio": round(par / req, 2) if req else None})
    return sorted(out, key=lambda v: -(v["ratio"] or 0))


def parse_lvs_rpt(text: str) -> dict[str, Any]:
    """Netgen's LVS report: its verdict line and the lines that say what differs."""
    lines = [l.strip() for l in text.splitlines() if _LVS_LINE.search(l)]
    verdict = next((l for l in reversed(lines) if l.startswith("Final result") or "match" in l.lower()), None)
    matched = any("match uniquely" in l for l in lines) and not any(
        "not match" in l or "port errors" in l or "mismatch" in l.lower() for l in lines)
    return {"matched": matched, "verdict": verdict, "differences": [l for l in lines if l != verdict][:20]}


HINTS = {
    "drc": ["Look at where the boxes are: on the die edge or ring, the power grid (set PDN_* variables) or inside a macro.",
            "Routing-density DRC usually goes away with a larger die or lower density: lower FP_CORE_UTIL or PL_TARGET_DENSITY_PCT.",
            "Violations of a hard macro (SRAM, IP) are the macro's own: check that its GDS matches the PDK's."],
    "antenna": ["Raise DRT_ANTENNA_REPAIR_ITERS (and GRT_ANTENNA_REPAIR_ITERS) so the router has more passes to fix them.",
                "Set DIODE_ON_PORTS to 'in' or 'both' to put protection diodes on input ports, or enable RUN_HEURISTIC_DIODE_INSERTION."],
    "lvs": ["The first differences below name what does not match: missing or extra devices and nets are usually unconnected "
            "power pins or a macro without its SPICE view; pin lists that differ mean the top-level ports changed.",
            "A black-boxed cell (a module the flow does not know) shows up as 'no matching' on one side."],
    "routing": ["Detailed routing left DRC errors: lower FP_CORE_UTIL or PL_TARGET_DENSITY_PCT, or give the die more room."],
}


def violations(p: Project) -> dict[str, Any]:
    """What is wrong with the last build's signoff, in detail: the DRC rules and where, the LVS differences, the antenna nets,
    each with hints. Reads the reports of whatever ran (the flow may have stopped early); `clean` when nothing is wrong."""
    rd = run_dir(p)
    m = read_metrics(p)
    if m is None:
        raise ToolError(f"{p.rel(rd)} has no results. Run build first.")
    out: dict[str, Any] = {}

    def first(pattern: str) -> Path | None:
        return next(iter(sorted(rd.glob(pattern))), None)

    seen = []
    magic = first("*-magic-drc/reports/drc.magic.rpt")
    if magic:
        seen.append("drc")
        rules = parse_magic_drc(_text(magic))
        if rules:
            out["drc"] = {"tool": "magic", "count": sum(r["count"] for r in rules), "rules": rules[:MAX_RULES],
                          "rules_omitted": max(0, len(rules) - MAX_RULES), "report": p.rel(magic), "hints": HINTS["drc"]}
    kl = first("*-klayout-drc/reports/drc.klayout.json")
    if kl:
        seen.append("klayout_drc")
        try:
            counts = {k: v for k, v in json.loads(_text(kl)).items() if isinstance(v, (int, float)) and v}
        except json.JSONDecodeError:
            counts = {}
        if counts:
            out["klayout_drc"] = {"count": sum(counts.values()), "rules": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:MAX_RULES]),
                                  "report": p.rel(kl), "hints": HINTS["drc"]}
    lvs = first("*-netgen-lvs/reports/lvs.netgen.rpt")
    if lvs:
        seen.append("lvs")
        parsed = parse_lvs_rpt(_text(lvs))
        errs = {k: v for k, v in m.items() if k.startswith("design__lvs_") and v}
        if not parsed["matched"] or errs:
            out["lvs"] = {**parsed, "counts": errs, "report": p.rel(lvs), "hints": HINTS["lvs"]}
    ant = first("*-openroad-checkantennas-1/reports/antenna.rpt") or first("*-openroad-checkantennas/reports/antenna.rpt")
    if ant:
        seen.append("antenna")
        viol = parse_antenna_rpt(_text(ant))
        if viol:
            out["antenna"] = {"count": len(viol), "worst": viol[:MAX_RULES], "report": p.rel(ant), "hints": HINTS["antenna"]}
    if m.get("route__drc_errors"):
        out["routing"] = {"count": m["route__drc_errors"], "hints": HINTS["routing"]}
    if not seen:
        raise ToolError("No DRC, LVS or antenna report in the last build: run build(until='bitstream') (designs with SRAM "
                        "macros skip DRC and LVS).")
    res: dict[str, Any] = {"clean": not out, "checked": seen, **out}
    if p.cfg["macros"]:
        res["not_run"] = "DRC and LVS are not run for designs with macros."
    return res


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
    if kind == "violations":
        return {"ok": True, "kind": kind, "stage": stage, "parsed": violations(p)}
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
        if p.cfg["macros"] and kind != "antenna":
            raise ToolError(f"{kind} is not run for designs with macros (Magic cannot read the SRAM macros' GDS).")
        parsed = parse_signoff(m, _manufacturability(p))
        names = {"drc": "*-magic-drc/reports/drc.magic.rpt", "lvs": "*-netgen-lvs/reports/lvs.netgen.rpt",
                 "antenna": "*-openroad-checkantennas-1/reports/antenna_summary.rpt"}
        f = next(iter(rd.glob(names[kind])), None)
        if not f:
            raise ToolError(f"{kind} is checked by the full flow: run build(until='bitstream').")
    else:
        raise ToolError("With toolchain asic get_report supports utilization (stage synth: cell counts; route: area), "
                        "timing_summary, timing_paths (worst corner; delay_type 'min' for hold), power, drc, lvs, antenna and violations.")
    if not f or not f.is_file():
        raise ToolError(f"The {kind} report does not exist for this build; run build first.")
    text, truncated = parse.clip(f.read_text(errors="replace"), max_chars)
    return {"ok": True, "kind": kind, "stage": stage, "file": p.rel(f), "parsed": parsed, "text": text, "truncated": truncated}
