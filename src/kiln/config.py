"""Project configuration (fpga.json), path confinement and input validation.

Everything an LLM supplies that ends up in a Tcl script or command line is
validated here, so generated scripts cannot be broken or hijacked through the
project config.  (`run_tcl` is the one deliberate escape hatch.)
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_NAME = "fpga.json"
BUILD_DIR = "build"

DEFAULTS: dict[str, Any] = {
    "name": "design",
    "toolchain": "vivado",   # vivado (AMD) | ecp5 | ice40 | gowin (open source: yosys + nextpnr) | asic (LibreLane)
    "part": "",
    "top": "top",
    "sources": ["src/**/*.v", "src/**/*.sv", "src/**/*.vhd", "src/**/*.vhdl", "src/**/*.vh", "src/**/*.svh"],
    "constraints": ["constraints/*.xdc"],
    "include_dirs": [],
    "sim_sources": ["tb/**/*.v", "tb/**/*.sv", "tb/**/*.vhd", "tb/**/*.vhdl", "tb/**/*.vh", "tb/**/*.svh"],
    "sim_top": "tb",
    "vhdl2008": False,
    "generics": {},          # top-level generics / parameters, e.g. {"WIDTH": 8}
    "defines": {},           # Verilog defines, e.g. {"SYNTH": 1}
    "out_of_context": False,  # synthesize/implement without I/O (no pins needed)
    "directives": {},        # any of synth, opt, place, phys_opt, route
    "phys_opt": True,
    "flatten_hierarchy": "",  # none | rebuilt | full ("" = Vivado default)
    "jobs": 4,
    "clock_mhz": 0,          # open-source flows: nextpnr's target frequency (asic: LibreLane's clock period) when the constraints give none
    "sim_unisim": False,     # link Xilinx primitive models + glbl into simulation
    "asic": {},              # asic toolchain: LibreLane configuration variables, e.g. {"FP_CORE_UTIL": 30}
    "macros": {},            # asic toolchain: SRAM macros, {"sky130_sram_1kbyte_1rw1r_32x256_8": {"instances": {"u_ram": {"location": [x, y]}}}}
}

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PART = re.compile(r"^[A-Za-z0-9_\-]+$")
VALUE = re.compile(r"^[A-Za-z0-9_.\-']+$")
DIRECTIVE = re.compile(r"^[A-Za-z0-9_]+$")
SIM_TIME = re.compile(r"^\d+\s*(fs|ps|ns|us|ms|s)$")
_UNSAFE_PATH = re.compile(r"[{}\[\]$\"\\;\n\r\x00]")
SOURCE_KINDS = {".v": "verilog", ".sv": "systemverilog", ".vhd": "vhdl", ".vhdl": "vhdl"}
HEADER_EXTS = {".vh", ".svh"}
TOOLCHAINS = ("vivado", "ecp5", "ice40", "gowin", "asic")   # oss.FAMILIES holds the three in the middle
DIRECTIVE_STAGES = {"synth", "opt", "place", "phys_opt", "route"}


class ToolError(Exception):
    """A problem the caller can fix; reported as {"ok": false, "error": ...}."""


def env(name: str) -> str | None:
    """An environment variable of this project; the VIVIENDO_ name it had before the rename still works."""
    return os.environ.get(name) or os.environ.get(name.replace("KILN_", "VIVIENDO_", 1))


def workspace_root() -> Path:
    return Path(env("KILN_WORKSPACE") or os.getcwd()).resolve()


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


_WINDOWS = os.name == "nt"


def tcl_safe(path: str | Path) -> str:
    """Return the path, ready to put inside a Tcl {braced} word, or raise if it cannot be.

    On Windows the separators become "/" (Vivado's Tcl takes them, and "\\" is rejected below).
    On POSIX a backslash is a real filename character and stays rejected.
    """
    s = str(path)
    if _WINDOWS:
        s = s.replace("\\", "/")
    if _UNSAFE_PATH.search(s):
        raise ToolError(
            f"Path {s!r} contains a character that is not allowed in Vivado scripts "
            "(one of { } [ ] $ \" \\ ; or a newline). Rename the file or directory."
        )
    return s


def resolve_project_dir(project: str) -> Path:
    ws = workspace_root()
    root = (ws / (project or ".")).resolve()
    if not inside(root, ws):
        raise ToolError(f"Project {project!r} is outside the workspace {ws}.")
    return root


@dataclass
class Project:
    root: Path
    cfg: dict[str, Any]

    @property
    def build(self) -> Path:
        return self.root / BUILD_DIR

    @property
    def reports(self) -> Path:
        return self.build / "reports"

    def rel(self, p: Path | str) -> str:
        p = Path(p)
        return str(p.relative_to(self.root)) if inside(p, self.root) else str(p)

    # ---- loading -------------------------------------------------------
    @classmethod
    def load(cls, project: str) -> "Project":
        root = resolve_project_dir(project)
        cfg_path = root / CONFIG_NAME
        if not cfg_path.is_file():
            raise ToolError(
                f"No {CONFIG_NAME} in {root}. Call project_init first (or create it by hand)."
            )
        try:
            user = json.loads(cfg_path.read_text())
        except json.JSONDecodeError as e:
            raise ToolError(f"{CONFIG_NAME} is not valid JSON: {e}")
        if not isinstance(user, dict):
            raise ToolError(f"{CONFIG_NAME} must contain a JSON object.")
        unknown = sorted(set(user) - set(DEFAULTS))
        if unknown:
            raise ToolError(f"Unknown {CONFIG_NAME} keys {unknown}. Valid keys: {sorted(DEFAULTS)}")
        cfg = {**DEFAULTS, **user}
        validate(cfg)
        return cls(root, cfg)

    # ---- file sets -----------------------------------------------------
    def expand(self, patterns: list[str]) -> tuple[list[Path], list[str]]:
        """Expand globs relative to the project root. Returns (files, patterns_that_matched_nothing)."""
        files: list[Path] = []
        empty: list[str] = []
        for pat in patterns:
            hits = [
                Path(h).resolve()
                for h in sorted(glob.glob(str(self.root / pat), recursive=True))
                if os.path.isfile(h)
            ]
            hits = [h for h in hits if inside(h, self.root) and not inside(h, self.build)]
            if not hits:
                empty.append(pat)
            for h in hits:
                if h not in files:
                    files.append(h)
        return files, empty

    def design_files(self) -> "SourceSet":
        return self._classify(self.cfg["sources"])

    def sim_files(self) -> "SourceSet":
        return self._classify(self.cfg["sim_sources"], with_design=True)

    def _classify(self, patterns: list[str], with_design: bool = False) -> "SourceSet":
        files, _ = self.expand(patterns)
        if with_design:
            design, _ = self.expand(self.cfg["sources"])
            files = design + [f for f in files if f not in design]
        ss = SourceSet()
        inc = [self.root / d for d in self.cfg["include_dirs"]]
        for f in files:
            tcl_safe(f)
            ext = f.suffix.lower()
            if ext in SOURCE_KINDS:
                ss.by_kind.setdefault(SOURCE_KINDS[ext], []).append(f)
                ss.ordered.append(f)
            elif ext in HEADER_EXTS:
                if f.parent not in inc:
                    inc.append(f.parent)
            else:
                raise ToolError(
                    f"Unsupported source type {f.suffix!r} for {self.rel(f)}. "
                    "Use .v, .sv, .vhd/.vhdl (headers .vh/.svh are auto-added to include dirs)."
                )
        for d in inc:
            tcl_safe(d)
        ss.include_dirs = inc
        return ss

    def constraint_files(self) -> tuple[list[Path], list[str]]:
        if self.cfg["toolchain"] == "vivado":
            ext = ".xdc"
        elif self.cfg["toolchain"] == "asic":
            ext = ".sdc"
        else:
            from .oss import fam
            ext = fam(self).constraints
        patterns = self.cfg["constraints"]
        if patterns == DEFAULTS["constraints"] and ext != ".xdc":
            patterns = [f"constraints/*{ext}"]
        files, empty = self.expand(patterns)
        for f in files:
            tcl_safe(f)
            if f.suffix.lower() != ext:
                raise ToolError(f"Constraint file {self.rel(f)} must be {ext} for toolchain {self.cfg['toolchain']!r}")
        return files, empty


@dataclass
class SourceSet:
    by_kind: dict[str, list[Path]] = field(default_factory=dict)
    ordered: list[Path] = field(default_factory=list)
    include_dirs: list[Path] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.ordered)


def validate(cfg: dict[str, Any]) -> None:
    def need(cond: bool, msg: str):
        if not cond:
            raise ToolError(f"{CONFIG_NAME}: {msg}")

    for key in ("sources", "constraints", "include_dirs", "sim_sources"):
        need(
            isinstance(cfg[key], list) and all(isinstance(x, str) for x in cfg[key]),
            f"{key} must be a list of strings",
        )
        for x in cfg[key]:
            need(not os.path.isabs(x) and ".." not in Path(x).parts, f"{key} entry {x!r} must be a relative path inside the project")
            tcl_safe(x)
    need(cfg["toolchain"] in TOOLCHAINS, f"toolchain must be one of {list(TOOLCHAINS)}")
    if cfg["toolchain"] == "asic":
        from .asic import parse_part, validate_macros, validate_overrides
        need(isinstance(cfg["part"], str), "part must be a string")
        if cfg["part"]:
            parse_part(cfg["part"])
        validate_overrides(cfg["asic"])
        validate_macros(cfg["macros"])
        need(not cfg["macros"] or cfg["part"] == "sky130A", "macros (SRAM) are known for the sky130A PDK only")
        need(not cfg["sim_unisim"], "sim_unisim links Xilinx models and does not apply to the asic toolchain")
    elif cfg["toolchain"] != "vivado":
        from .oss import parse_part
        need(isinstance(cfg["part"], str), "part must be a string")
        if cfg["part"]:
            parse_part(cfg["toolchain"], cfg["part"])
    else:
        need(isinstance(cfg["part"], str) and (cfg["part"] == "" or PART.match(cfg["part"])), "part must look like xc7a35ticsg324-1L")
    need(cfg["toolchain"] == "asic" or not cfg["macros"], "macros are for the asic toolchain")
    need(isinstance(cfg["clock_mhz"], (int, float)) and not isinstance(cfg["clock_mhz"], bool) and 0 <= cfg["clock_mhz"] <= 10000, "clock_mhz must be a number 0..10000")
    need(isinstance(cfg["top"], str) and IDENT.match(cfg["top"]), "top must be a module/entity name")
    need(isinstance(cfg["sim_top"], str) and IDENT.match(cfg["sim_top"]), "sim_top must be a module/entity name")
    need(isinstance(cfg["name"], str) and IDENT.match(cfg["name"]), "name must be an identifier")
    for key in ("generics", "defines"):
        need(isinstance(cfg[key], dict), f"{key} must be an object")
        for k, v in cfg[key].items():
            need(IDENT.match(k) is not None, f"{key} name {k!r} is not an identifier")
            need(VALUE.match(str(v)) is not None, f"{key} value {v!r} may only contain letters, digits, _ . - '")
    need(isinstance(cfg["directives"], dict), "directives must be an object")
    for k, v in cfg["directives"].items():
        need(k in DIRECTIVE_STAGES, f"directives key {k!r} must be one of {sorted(DIRECTIVE_STAGES)}")
        need(isinstance(v, str) and DIRECTIVE.match(v) is not None, f"directive {v!r} is not valid")
    need(cfg["flatten_hierarchy"] in ("", "none", "rebuilt", "full"), "flatten_hierarchy must be none, rebuilt or full")
    need(isinstance(cfg["jobs"], int) and 1 <= cfg["jobs"] <= 32, "jobs must be an integer 1..32")
    for key in ("vhdl2008", "out_of_context", "phys_opt", "sim_unisim"):
        need(isinstance(cfg[key], bool), f"{key} must be true or false")
