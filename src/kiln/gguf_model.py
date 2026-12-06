"""Read a GGUF model: architecture, hyperparameters, tensors, and what it costs to run on a board."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .config import ToolError

# Approximate figures for planning, not guarantees.
# KV260 (K26 SOM): 64-bit DDR4-2400 = 19.2 GB/s peak; 144 BRAM36 + 64 URAM = ~2.9 MB on-chip.
# PYNQ-Z2 (XC7Z020): 32-bit DDR3-1066 = ~4.3 GB/s peak; 140 BRAM36 = ~630 KB on-chip.
BOARDS: dict[str, dict[str, Any]] = {
    "kv260": {"part": "xck26-sfvc784-2LV-c", "ddr_bytes": 4 << 30, "ddr_gbps": 19.2, "onchip_bytes": 2_900_000, "dsp": 1248, "lut": 117_120},
    "pynq_z2": {"part": "xc7z020clg400-1", "ddr_bytes": 512 << 20, "ddr_gbps": 4.3, "onchip_bytes": 630_000, "dsp": 220, "lut": 53_200},
}
# Sustained DDR efficiency is well below peak; use this for a "realistic" ceiling.
DDR_EFFICIENCY = 0.6

# Architectures the reference implements, and how each applies RoPE (llama.cpp's rope type).
REFERENCE_ARCHS = {"llama": "norm"}


@dataclass
class Hparams:
    arch: str
    n_layer: int
    n_embd: int
    n_ff: int
    n_head: int
    n_head_kv: int
    n_ctx: int
    n_rot: int
    rope_base: float
    eps: float
    n_vocab: int

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


class GGUFModel:
    def __init__(self, path: Path):
        import gguf

        try:
            self.reader = gguf.GGUFReader(str(path))
        except Exception as e:  # not a GGUF file, truncated, ...
            raise ToolError(f"Cannot read {path.name} as GGUF: {e}")
        self.path = path
        self.tensors = {t.name: t for t in self.reader.tensors}

    def field(self, key: str, default: Any = None) -> Any:
        f = self.reader.fields.get(key)
        return default if f is None else f.contents()

    @cached_property
    def hparams(self) -> Hparams:
        arch = self.field("general.architecture", "")
        a = lambda k, d=None: self.field(f"{arch}.{k}", d)
        n_embd, n_head = a("embedding_length"), a("attention.head_count")
        if not (n_embd and n_head and a("block_count")):
            raise ToolError(f"{self.path.name}: missing {arch}.embedding_length / attention.head_count / block_count.")
        tokens = self.reader.fields.get("tokenizer.ggml.tokens")
        emb = self.tensors.get("token_embd.weight")
        return Hparams(
            arch=arch, n_layer=a("block_count"), n_embd=n_embd, n_ff=a("feed_forward_length", 0),
            n_head=n_head, n_head_kv=a("attention.head_count_kv", n_head), n_ctx=a("context_length", 0),
            n_rot=a("rope.dimension_count", n_embd // n_head), rope_base=float(a("rope.freq_base", 10000.0)),
            eps=float(a("attention.layer_norm_rms_epsilon", 1e-5)),
            n_vocab=len(tokens.data) if tokens else int(emb.shape[1]) if emb is not None else 0,
        )

    @cached_property
    def vocab(self) -> list[str]:
        f = self.reader.fields.get("tokenizer.ggml.tokens")
        return [] if f is None else list(f.contents())

    def token_text(self, ids: list[int]) -> str:
        v = self.vocab
        return "".join(v[i] if 0 <= i < len(v) else f"<{i}>" for i in ids).replace("\u2581", " ")

    def weight(self, name: str) -> np.ndarray:
        """Dequantized float32 tensor; matrices come back as (out_features, in_features)."""
        import gguf

        t = self.tensors.get(name)
        if t is None:
            raise ToolError(f"{self.path.name} has no tensor {name!r}.")
        w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)
        return w.reshape([int(d) for d in reversed(t.shape)])

    def summary(self, board: str | dict[str, Any]) -> dict[str, Any]:
        import gguf

        hp = self.hparams
        by_type: dict[str, dict[str, Any]] = defaultdict(lambda: {"tensors": 0, "bytes": 0, "elements": 0})
        groups: dict[str, dict[str, Any]] = {}
        total = 0
        for t in self.reader.tensors:
            tt = t.tensor_type.name
            by_type[tt]["tensors"] += 1
            by_type[tt]["bytes"] += int(t.n_bytes)
            by_type[tt]["elements"] += int(t.n_elements)
            total += int(t.n_bytes)
            key = re.sub(r"^blk\.\d+\.", "blk.N.", t.name)  # one row per tensor kind, not per layer
            g = groups.setdefault(key, {"name": key, "shape": [int(d) for d in t.shape], "types": set(), "count": 0, "bytes": 0})
            g["types"].add(tt)
            g["count"] += 1
            g["bytes"] += int(t.n_bytes)
        for tt, d in by_type.items():
            block, size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType[tt]]
            d.update(block_size=block, bytes_per_block=size, bits_per_weight=round(8 * size / block, 3))
        tensors = [{**g, "types": sorted(g["types"])} for g in groups.values()]

        # Decode reads every weight once per token, except the embedding table (one row).
        emb = self.tensors.get("token_embd.weight")
        emb_row = int(emb.n_bytes) // int(emb.shape[1]) if emb is not None else 0
        per_token = total - (int(emb.n_bytes) if emb is not None else 0) + emb_row
        if "output.weight" not in self.tensors and emb is not None:
            per_token += int(emb.n_bytes)  # tied output head reads the full embedding table
        kv_bytes = 2 * hp.n_layer * hp.n_ctx * hp.n_head_kv * hp.head_dim * 2  # fp16 K and V

        res: dict[str, Any] = {
            "ok": True, "file": self.path.name, "file_bytes": self.path.stat().st_size,
            "architecture": hp.arch, "name": self.field("general.name", ""),
            "hparams": {**hp.__dict__, "head_dim": hp.head_dim},
            "parameters": sum(d["elements"] for d in by_type.values()),
            "weight_bytes": total, "bytes_read_per_token": per_token,
            "kv_cache_bytes_fp16_full_context": kv_bytes,
            "quant_types": dict(by_type), "tensors": tensors,
            "reference_supported": hp.arch in REFERENCE_ARCHS,
        }
        if not res["reference_supported"]:
            res["reference_note"] = f"The reference forward pass supports {sorted(REFERENCE_ARCHS)} only."
        if board:
            res["board"] = board_fit(board, total, per_token, kv_bytes)
        return res


def board_fit(board: str | dict[str, Any], weight_bytes: int, per_token: int, kv_bytes: int) -> dict[str, Any]:
    """`board` is a name from BOARDS or a custom dict with ddr_gbps, ddr_bytes and onchip_bytes."""
    if isinstance(board, dict):
        b, board = board, "custom"
    else:
        b = BOARDS.get(board)
    if b is None:
        raise ToolError(f"Unknown board {board!r}. Known: {sorted(BOARDS)}, or describe your own with "
                        "ddr_gbps, ddr_gb and onchip_mb.")
    peak = b["ddr_gbps"] * 1e9 / per_token
    onchip = weight_bytes <= b["onchip_bytes"]
    fits_ddr = weight_bytes + kv_bytes <= b["ddr_bytes"] * 0.75  # leave room for Linux on the ARM cores
    if onchip:
        bound = "Weights fit on-chip: speed is limited by compute (DSPs), not DDR."
    elif fits_ddr:
        bound = "Weights stream from DDR every token: speed is limited by memory bandwidth."
    else:
        bound = "Weights + KV cache do not fit in the board's DDR. Use a smaller model or stronger quantization."
    res = {"board": board, **b, "weights_fit_on_chip": onchip, "fits_in_ddr": fits_ddr, "assessment": bound}
    if not onchip and fits_ddr:
        res["tokens_per_s_ceiling_peak_bw"] = round(peak, 1)
        res["tokens_per_s_ceiling_realistic"] = round(peak * DDR_EFFICIENCY, 1)
    return res


def open_model(path: Path) -> GGUFModel:
    if not path.is_file():
        raise ToolError(f"{path} does not exist.")
    return GGUFModel(path)


def chip_fit(chip: str, die_mm2: float, sram_fraction: float, ext_gbps: float, s: dict[str, Any]) -> dict[str, Any]:
    """Size a model against a custom chip: what fits on a die of `die_mm2` on an open PDK, and tokens/s from it.

    `chip` is a PDK (sky130A, gf180mcuD; die_mm2 required) or a shuttle slot (wafer.space/1x1, ...; die_mm2 defaults to its
    core). `sram_fraction` of the die is SRAM macros, the rest logic; `ext_gbps` is the external memory bandwidth for
    whatever does not fit on-chip. `s` is the summary of the model. Densities are kiln's measurements (asic.PDKS): a rough
    plan, not a result of place and route."""
    from . import asic, shuttle

    if chip in shuttle.SLOTS:
        slot = shuttle.SLOTS[chip]
        pdk_name, die = slot.pdk, die_mm2 or slot.core_mm2
        where = f"{chip}: its core is {slot.core_mm2} mm2 (the pad ring and seal ring are outside it)"
    elif chip in asic.PDKS:
        pdk_name, die, where = chip, die_mm2, f"{chip} with a die of {die_mm2} mm2"
        if die <= 0:
            raise ToolError("For a PDK, give die_mm2 (the area available to the design, in mm2).")
    else:
        raise ToolError(f"Unknown chip {chip!r}; give a PDK {sorted(asic.PDKS)} with die_mm2, or a shuttle slot {sorted(shuttle.SLOTS)}.")
    if not 0.05 <= sram_fraction <= 0.95:
        raise ToolError("sram_fraction must be between 0.05 and 0.95.")
    pdk = asic.PDKS[pdk_name]
    weights, per_token, kv = s["weight_bytes"], s["bytes_read_per_token"], s["kv_cache_bytes_fp16_full_context"]
    sram_bytes = die * sram_fraction * pdk.sram_kb_mm2 * 1024
    logic_mm2 = die * (1 - sram_fraction)
    macs = int(logic_mm2 * 1e6 / pdk.mac_die_um2)
    macs_per_token = s["parameters"]
    compute = macs * pdk.mac_mhz * 1e6 / macs_per_token
    on_chip = weights <= sram_bytes
    streamed = max(per_token - sram_bytes, 0)
    memory = ext_gbps * 1e9 / streamed if streamed else None
    tps = min(x for x in (compute, memory) if x is not None)
    if on_chip:
        bound = "Weights fit in on-chip SRAM: speed is limited by compute (MAC count x clock)."
    elif memory is not None and memory < compute:
        bound = f"Most weights stream from external memory ({ext_gbps} GB/s): speed is limited by that bandwidth."
    else:
        bound = "Compute-limited."
    return {
        "chip": chip, "pdk": pdk_name, "area": where, "die_mm2": round(die, 3), "sram_fraction": sram_fraction,
        "sram_bytes": int(sram_bytes), "weights_fit_on_chip": on_chip, "kv_cache_fits_too": weights + kv <= sram_bytes,
        "die_mm2_for_weights_in_sram": round(weights / (pdk.sram_kb_mm2 * 1024) / sram_fraction, 2),
        "mac_units": macs, "mac_mhz": pdk.mac_mhz, "macs_per_token": macs_per_token,
        "tokens_per_s_compute_ceiling": round(compute, 2),
        "external_gbps": ext_gbps, "bytes_streamed_per_token": int(streamed),
        "tokens_per_s_memory_ceiling": None if memory is None else round(memory, 2),
        "tokens_per_s_ceiling": round(tps, 2), "assessment": bound,
        "assumptions": (f"SRAM {pdk.sram_kb_mm2} KB/mm2 (the PDK's densest macro), one 8x8 MAC with accumulator per "
                        f"{pdk.mac_die_um2:,.0f} um2 of logic die at {pdk.mac_mhz} MHz (kiln's own place-and-route of an unpipelined MAC), "
                        "one MAC per weight per token, no control logic, buffers or pad ring. Pipelining raises the clock and the area."),
    }
