"""Locate the Vivado installation and its command-line tools."""
from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path

from .config import ToolError

# <root>/Vivado/<version>/bin up to 2024.x; <root>/<version>/Vivado/bin from 2025.1.
_SEARCH = [
    f"{root}/{layout}"
    for root in ("/tools/Xilinx", "/opt/Xilinx", "/opt/xilinx", "~/Xilinx", "C:/Xilinx")
    for layout in ("Vivado/*/bin", "*/Vivado/bin")
]


def _version_key(p: str) -> tuple:
    m = re.search(r"(?:^|[/\\])(\d{4}(?:\.\d+)+)(?=[/\\])", p)
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)


def find_vivado() -> Path:
    """VIVADO_BIN (file, or a bin directory) > PATH > well-known install dirs (newest wins)."""
    env = os.environ.get("VIVADO_BIN")
    if env:
        p = Path(env).expanduser()
        if p.is_dir():
            p = p / ("vivado.bat" if os.name == "nt" else "vivado")
        if p.is_file():
            return p
        raise ToolError(f"VIVADO_BIN={env!r} does not point to a vivado executable.")
    found = shutil.which("vivado")
    if found:
        return Path(found)
    for pat in sorted((g for s in _SEARCH for g in glob.glob(os.path.expanduser(s))), key=_version_key, reverse=True):
        exe = Path(pat) / ("vivado.bat" if os.name == "nt" else "vivado")
        if exe.is_file():
            return exe
    raise ToolError(
        "Vivado not found. Put `vivado` on PATH (source <install>/settings64.sh) "
        "or set VIVADO_BIN to the executable or its bin directory."
    )


def find_tool(name: str) -> Path:
    """xvlog / xvhdl / xelab / xsim live next to the vivado executable."""
    vivado = find_vivado()
    for cand in (vivado.parent / name, vivado.parent / f"{name}.bat"):
        if cand.is_file():
            return cand
    found = shutil.which(name)
    if found:
        return Path(found)
    raise ToolError(f"{name} not found next to {vivado}.")


def vivado_argv(script: Path) -> list[str]:
    return [str(find_vivado()), "-mode", "batch", "-nolog", "-nojournal", "-notrace", "-source", str(script)]


def install_root() -> Path:
    return find_vivado().resolve().parent.parent
