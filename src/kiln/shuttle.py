"""Shuttle slots: the die and core sizes a design has to fit, and a readiness check of a finished asic build against them.

The figures come from the shuttle operators' own documentation (wafer.space's GF180MCU slot pages and its
gf180mcu-project-template; the Caravel README for ChipFoundry's chipIgnite). kiln's flow has no pad ring or seal ring generator, so
those are reported as not checked, with what to do about them, instead of being passed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Project, ToolError


@dataclass(frozen=True)
class Slot:
    pdk: str
    die_um: tuple[float, float]       # whole die, seal ring included
    core_um: tuple[float, float] | None   # area inside the pad ring (None: the whole die is the design's)
    io: int                           # signal pads of the default pad ring
    max_io: int                       # with a custom pad ring
    seal_ring_um: float
    top: str | None                   # required top module name
    notes: str

    @property
    def core_mm2(self) -> float:
        w, h = self.core_um or self.die_um
        return round(w * h / 1e6, 2)


# wafer.space GF180MCU slots (https://wafer.space/price, mithro.github.io/gf180mcu-project-template). The slot names are
# the template's SLOT values. A design for a slot is the template's chip_top (pad ring, seal ring, chip ID) around a
# `chip_core`; the core is the area that is yours.
_WS = "Built from wafer-space/gf180mcu-project-template (pad ring and seal ring come from it); check the layout with wafer-space/gf180mcu-precheck."
SLOTS: dict[str, Slot] = {
    "wafer.space/1x1": Slot("gf180mcuD", (3930, 5120), (3050, 4240), 56, 168, 26, None, _WS),
    "wafer.space/0p5x1": Slot("gf180mcuD", (1940, 5120), (1050, 4240), 56, 122, 26, None, _WS),
    "wafer.space/1x0p5": Slot("gf180mcuD", (3930, 2530), (3050, 1650), 56, 108, 26, None, _WS),
    "wafer.space/0p5x0p5": Slot("gf180mcuD", (1940, 2530), (1050, 1650), 48, 48, 26, None, _WS),
    # Caravel's user project area (efabless/caravel README): 2.92 x 3.52 mm, 38 GPIOs, fixed pin order and DEF template.
    "chipignite/user_project_wrapper": Slot(
        "sky130A", (2920, 3520), None, 38, 38, 0, "user_project_wrapper",
        "Caravel's user_project_wrapper: fixed die, pin names and order (38 GPIOs, wishbone, logic analyzer) and power pins from the caravel_user_project template; "
        "run `cf precheck` (ChipFoundry's CLI) on the result."),
}
TOLERANCE_UM = 1.0


def describe() -> dict[str, Any]:
    out = {}
    for name, s in SLOTS.items():
        out[name] = {"pdk": s.pdk, "die_um": list(s.die_um), "core_um": list(s.core_um) if s.core_um else None,
                     "core_mm2": s.core_mm2, "default_io_pads": s.io, "max_io_pads": s.max_io, "seal_ring_um": s.seal_ring_um}
        if s.top:
            out[name]["top_module"] = s.top
    return out


def slot(name: str) -> Slot:
    if name not in SLOTS:
        raise ToolError(f"Unknown shuttle {name!r}; known: {sorted(SLOTS)}.")
    return SLOTS[name]


def core_config(name: str) -> dict[str, Any]:
    """The `asic` variables that size the die to the slot's core (or whole die)."""
    s = slot(name)
    w, h = s.core_um or s.die_um
    return {"FP_SIZING": "absolute", "DIE_AREA": [0, 0, w, h]}


def _bbox(metrics: dict[str, Any]) -> tuple[float, float] | None:
    m = re.fullmatch(r"\s*([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)\s*", str(metrics.get("design__die__bbox", "")))
    if not m:
        return None
    x0, y0, x1, y1 = (float(v) for v in m.groups())
    return round(x1 - x0, 2), round(y1 - y0, 2)


def pad_pins(run: Any) -> int | None:
    """Pads a finished Caravel wrapper drives, or None when the top is not Caravel-shaped.

    A standard `user_project_wrapper` has ~637 top-level bits, but only `io_in`, `io_out` and `io_oeb` reach the 38
    pads, and those three are one pad three ways, so the count is one bus width. Wishbone, logic-analyzer and analog
    signals connect inside the Caravel harness and are not pins of the slot. The widths come from the run's final
    DEF, whose PINS section lists every bus bit as `name[i]`.
    """
    defs = sorted((Path(run) / "final" / "def").glob("*.def"))
    if not defs:
        return None
    width: dict[str, int] = {}
    inside = False
    with defs[0].open(errors="ignore") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("PINS "):
                inside = True
            elif s.startswith("END PINS"):
                break
            elif inside and s.startswith("- "):
                base = s[2:].split()[0].split("[")[0]
                width[base] = width.get(base, 0) + 1
    if not {"io_in", "io_out", "io_oeb", "la_data_in"} <= set(width):
        return None
    return max(width["io_in"], width["io_out"], width["io_oeb"])


def check(p: Project, name: str, metrics: dict[str, Any] | None, stages: list[str], manufacturability: dict[str, str] | None,
          timing_met: bool | None, has_gds: bool, pads: int | None = None) -> dict[str, Any]:
    """Checks of the last build against a slot: [{check, status: pass|fail|warn|not_checked, detail}], and `ready` (no fail)."""
    s = slot(name)
    rows: list[dict[str, str]] = []

    def add(check_: str, status: str, detail: str) -> None:
        rows.append({"check": check_, "status": status, "detail": detail})

    if p.cfg["toolchain"] != "asic":
        raise ToolError("shuttle_check needs toolchain asic.")
    part = p.cfg["part"]
    add("pdk", "pass" if part == s.pdk else "fail", f"{name} is made on {s.pdk}; this project's part is {part or 'unset'}.")
    if "bitstream" not in stages:
        add("flow", "fail", f"The full flow has not completed (stages: {stages or 'none'}): run build(until='bitstream').")
    else:
        add("flow", "pass", "All stages of the flow completed.")
    add("gds", "pass" if has_gds else "fail",
        "A GDSII was written." if has_gds else "No GDSII in the run's final/ directory.")
    if manufacturability:
        bad = {k: v for k, v in manufacturability.items() if v != "Passed"}
        add("signoff", "fail" if bad else "pass", f"DRC / LVS / antenna: {manufacturability}")
    else:
        add("signoff", "fail" if p.cfg["macros"] else "not_checked",
            "DRC and LVS did not run (designs with SRAM macros skip them, as Magic cannot read the OpenRAM GDS): the "
            "shuttle's own precheck will run them." if p.cfg["macros"] else "No DRC / LVS verdict in the last build.")
    if timing_met is False:
        add("timing", "fail", "Setup or hold timing is not met at the target clock.")
    elif timing_met is None:
        add("timing", "warn", "Timing was not analysed (no clock found).")
    else:
        add("timing", "pass", "Setup and hold timing are met at all corners.")

    size = _bbox(metrics or {})
    if size is None:
        add("die_size", "fail", "The build has no die size (design__die__bbox).")
    else:
        w, h = size
        cw, ch = s.core_um or s.die_um
        dw, dh = s.die_um
        if abs(w - dw) <= TOLERANCE_UM and abs(h - dh) <= TOLERANCE_UM:
            add("die_size", "pass", f"The die is {w} x {h} um: the whole slot ({dw} x {dh}), pad ring and seal ring included.")
        elif s.core_um is not None and w <= cw + TOLERANCE_UM and h <= ch + TOLERANCE_UM:
            add("die_size", "pass", f"The die is {w} x {h} um and fits the slot's core ({cw} x {ch}): use it as the core of "
                                    "the slot's top level, which adds the pad ring and the seal ring.")
        else:
            add("die_size", "fail", f"The die is {w} x {h} um; the slot's core is {cw} x {ch} and its whole die {dw} x {dh}. "
                                    f"Size it with the `asic` variables {core_config(name)}.")
    if s.top and p.cfg["top"] != s.top:
        add("top_module", "fail", f"The top module must be named {s.top}; fpga.json's top is {p.cfg['top']}.")
    elif s.top:
        add("top_module", "pass", f"Top module is {s.top}.")
    # A name is not a pinout: a wrapper called user_project_wrapper with 308 ports cannot sit in a 38-pad ring. A
    # Caravel-shaped top is the exception the other way: its ~637 bits are mostly harness-facing, and only the io_*
    # buses reach pads, so those are what `pad_pins` counts.
    pins = (metrics or {}).get("design__io")
    if isinstance(pins, (int, float)) and not isinstance(pins, bool):
        n = int(pins)
        if pads is None and "bitstream" not in stages:
            # No final DEF, so the top's port names could not be read: design__io counts every bit, and a Caravel
            # top's ~637 bits against 38 pads would read as a failure that says nothing. The flow check fails the
            # run already, so this is a warning rather than a second, misleading verdict.
            add("io_pins", "warn", f"The flow stopped before writing a final DEF, so the top's port names could not be "
                                    f"read; design__io is {n} and the slot has {s.io} signal pads. Finish the flow to "
                                    f"check the pinout.")
        else:
            pad = pads if pads is not None else n
            if pad > s.max_io:
                add("io_pins", "fail", f"The top has {n} ports; the slot's pad ring has {s.io} signal pads ({s.max_io} with a "
                                        f"custom ring). A design this wide needs a pinout and a bus bridge — a serial or "
                                        f"wishbone interface inside the slot's fixed pad list — not a wider ring.")
            elif pads is not None:
                add("io_pins", "pass", f"The top has {n} ports, {pad} of them the io_in/io_out/io_oeb pads (one pad three "
                                        f"ways), so they fit the slot's {s.io} signal pads; the wishbone, logic-analyzer and "
                                        f"analog bits connect inside the Caravel harness.")
            else:
                add("io_pins", "pass", f"The top's {n} ports fit the slot's {s.io} signal pads.")
    add("pad_ring_and_seal_ring", "not_checked", s.notes)
    return {"ok": True, "shuttle": name, "ready": not any(r["status"] == "fail" for r in rows), "checks": rows,
            "slot": describe()[name]}
