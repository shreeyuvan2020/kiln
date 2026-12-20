"""Golden reference for model hardware: a NumPy forward pass that records every intermediate
stage, test-vector files for testbenches, and a comparator that finds the first stage where a
simulation diverges.

The math follows llama.cpp's llama graph (RMSNorm, RoPE "norm" mode, GQA attention, SwiGLU FFN).
activations="f32": every matmul in float32 on dequantized weights.
activations="q8_0": exactly what the hardware computes, the bit-exact target for the RTL. Each weight
matmul quantizes its input to Q8_0 blocks (as llama.cpp's CPU backend does) and is evaluated exactly
(quant.py); everything else is hardware float32 (hwmath.py): IEEE operations in a fixed order.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from . import hwmath as hm
from . import quant
from .config import ToolError
from .gguf_model import REFERENCE_ARCHS, GGUFModel

CACHE_LIMIT_BYTES = 512 << 20  # keep dequantized weights in memory when the model is this small
LAYER_STAGES = (
    "attn_norm", "q_proj", "k_proj", "v_proj", "q_rope", "k_rope", "attn", "attn_out",
    "resid_attn", "ffn_norm", "gate", "up", "act", "ffn_down", "out",
)
# The full-model flat layout: file stem -> GGUF tensor, in the order a streaming model reads them.
FLAT_KINDS = (("Q", "attn_q"), ("K", "attn_k"), ("V", "attn_v"), ("O", "attn_output"),
              ("G", "ffn_gate"), ("U", "ffn_up"), ("D", "ffn_down"))
# A model testbench's combined dump: kind -> stage name; kinds 1-8 repeat per layer.
DUMP_KINDS = {0: "embd", 1: "q_proj", 2: "k_proj", 3: "v_proj", 4: "q_rope", 5: "k_rope", 6: "attn",
              7: "resid_attn", 8: "out", 9: "out_norm", 10: "logits"}
HEAD_STAGES = {"q_proj", "k_proj", "v_proj", "q_rope", "k_rope", "attn"}
# (output stage, input stage, weight tensor) of each weight matmul in a layer
LAYER_MATMULS = (
    ("q_proj", "attn_norm", "attn_q"), ("k_proj", "attn_norm", "attn_k"), ("v_proj", "attn_norm", "attn_v"),
    ("attn_out", "attn", "attn_output"), ("gate", "ffn_norm", "ffn_gate"), ("up", "ffn_norm", "ffn_up"),
    ("ffn_down", "act", "ffn_down"),
)
ACTIVATIONS = ("f32", "q8_0")


class Reference:
    def __init__(self, model: GGUFModel, activations: str = "f32"):
        if activations not in ACTIVATIONS:
            raise ToolError(f"activations must be one of {ACTIVATIONS}")
        self.act = activations
        hp = model.hparams
        if hp.arch not in REFERENCE_ARCHS:
            raise ToolError(f"The reference supports {sorted(REFERENCE_ARCHS)}; this model is {hp.arch!r}.")
        if hp.n_head % hp.n_head_kv:
            raise ToolError("head_count must be a multiple of head_count_kv.")
        self.m, self.hp = model, hp
        f32_bytes = 4 * sum(int(t.n_elements) for t in model.reader.tensors)
        self._cache: dict[str, Any] | None = {} if f32_bytes <= CACHE_LIMIT_BYTES else None

    def _cached(self, key: str, load):
        if self._cache is None:
            return load()
        if key not in self._cache:
            self._cache[key] = load()
        return self._cache[key]

    def w(self, name: str) -> np.ndarray:
        return self._cached(name, lambda: self.m.weight(name))

    def wq(self, name: str) -> tuple[str, np.ndarray, np.ndarray]:
        """(type, signed integer weights (rows, nb, 32), fp16 scale bits (rows, nb))."""
        def load():
            tt, d, qs = quant.raw_blocks(self.m.tensors[name])
            return tt, quant.block_values(tt, qs), d
        return self._cached("q:" + name, load)

    def mm(self, x: np.ndarray, name: str) -> np.ndarray:
        """x (T, in) times the weight matrix `name` (out, in) -> (T, out)."""
        if self.act == "f32":
            return x @ self.w(name).T
        _, wv, wd = self.wq(name)
        return quant.matvec_exact(wv, wd, *quant.quantize_q8_0(x))

    @property
    def hw(self) -> bool:
        return self.act == "q8_0"

    def add(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return hm.add(a, b) if self.hw else a + b

    def rmsnorm(self, x: np.ndarray, weight: str) -> np.ndarray:
        if self.hw:
            return hm.rmsnorm(x, self.w(weight), self.hp.eps)
        scale = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(self.hp.eps))
        return (x * scale.astype(np.float32)) * self.w(weight)

    def rope(self, x: np.ndarray, n_heads: int) -> np.ndarray:
        """llama.cpp rope "norm" mode: rotate adjacent pairs (2i, 2i+1) of the first n_rot dims of each head."""
        hp = self.hp
        T = x.shape[0]
        cos, sin = hm.rope_tables(T, hp.n_rot, hp.rope_base)
        if self.hw:
            return hm.rope(x, cos, sin, n_heads, hp.head_dim, hp.n_rot)
        x = x.reshape(T, n_heads, hp.head_dim).copy()
        cos, sin = cos[:, None, :], sin[:, None, :]
        x0, x1 = x[..., 0 : hp.n_rot : 2].copy(), x[..., 1 : hp.n_rot : 2].copy()
        x[..., 0 : hp.n_rot : 2] = x0 * cos - x1 * sin
        x[..., 1 : hp.n_rot : 2] = x0 * sin + x1 * cos
        return x.reshape(T, n_heads * hp.head_dim)

    @property
    def scale(self) -> np.float32:
        return np.float32(1.0 / np.sqrt(self.hp.head_dim))

    def attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        hp = self.hp
        if self.hw:
            return hm.attention(q, k, v, hp.n_head, hp.n_head_kv, hp.head_dim, self.scale)
        T, hd, group = q.shape[0], hp.head_dim, hp.n_head // hp.n_head_kv
        qh = q.reshape(T, hp.n_head, hd).transpose(1, 0, 2)                           # (H, T, hd)
        kh = np.repeat(k.reshape(T, hp.n_head_kv, hd).transpose(1, 0, 2), group, axis=0)
        vh = np.repeat(v.reshape(T, hp.n_head_kv, hd).transpose(1, 0, 2), group, axis=0)
        mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)
        scores = qh @ kh.transpose(0, 2, 1) * self.scale + mask
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs = scores / scores.sum(axis=-1, keepdims=True)
        return (probs @ vh).transpose(1, 0, 2).reshape(T, hp.n_head * hd)

    def forward(self, tokens: list[int], layers: set[int] | None = None) -> dict[str, np.ndarray]:
        """Run all positions causally. Returns {stage: array of shape (n_tokens, width)} in pipeline order."""
        hp = self.hp
        bad = [t for t in tokens if not 0 <= t < hp.n_vocab]
        if bad:
            raise ToolError(f"token ids {bad[:5]} are outside the vocabulary (0..{hp.n_vocab - 1}).")
        out: dict[str, np.ndarray] = {}
        keep = lambda layer: layers is None or layer in layers

        x = self.w("token_embd.weight")[tokens].astype(np.float32)
        out["embd"] = x
        for L in range(hp.n_layer):
            p = f"blk.{L}."
            s: dict[str, np.ndarray] = {}
            h = s["attn_norm"] = self.rmsnorm(x, p + "attn_norm.weight")
            q = s["q_proj"] = self.mm(h, p + "attn_q.weight")
            k = s["k_proj"] = self.mm(h, p + "attn_k.weight")
            v = s["v_proj"] = self.mm(h, p + "attn_v.weight")
            q = s["q_rope"] = self.rope(q, hp.n_head)
            k = s["k_rope"] = self.rope(k, hp.n_head_kv)
            attn = s["attn"] = self.attention(q, k, v)
            s["attn_out"] = self.mm(attn, p + "attn_output.weight")
            x = s["resid_attn"] = self.add(x, s["attn_out"])
            h = s["ffn_norm"] = self.rmsnorm(x, p + "ffn_norm.weight")
            gate = s["gate"] = self.mm(h, p + "ffn_gate.weight")
            up = s["up"] = self.mm(h, p + "ffn_up.weight")
            act = s["act"] = hm.silu_mul(gate, up) if self.hw else gate / (1.0 + np.exp(-gate)) * up
            s["ffn_down"] = self.mm(act, p + "ffn_down.weight")
            x = s["out"] = self.add(x, s["ffn_down"])
            if keep(L):
                out.update({f"L{L}.{k}": v.astype(np.float32, copy=False) for k, v in s.items()})
        out["out_norm"] = self.rmsnorm(x, "output_norm.weight")
        head = self.head
        out["logits"] = self.mm(out["out_norm"], head)
        return out

    @property
    def head(self) -> str:
        return "output.weight" if "output.weight" in self.m.tensors else "token_embd.weight"

    def generate(self, tokens: list[int], n_new: int) -> list[int]:
        """Greedy-extend `tokens` so test vectors follow a realistic sequence."""
        tokens = list(tokens)
        for _ in range(n_new):
            tokens.append(int(np.argmax(self.forward(tokens, layers=set())["logits"][-1])))
        return tokens


# ------------------------------------------------------------------ vector files
def _write_hex(path: Path, a: np.ndarray) -> None:
    np.savetxt(path, a.astype("<f4").reshape(-1).view("<u4"), fmt="%08x")


def write_model_vectors(model: GGUFModel, out_dir: Path, tokens: list[int]) -> dict[str, Any]:
    """The full-model flat layout: every weight as Q8_0 blocks, plus the norms, RoPE tables and attention scale.

    Written under <out_dir>/flat/ for a model that streams weights itself, rather than replaying one stage at a
    time. Matrices are `[layer][row][block]`: `row` is an output feature, `block` a Q8_0 block of 32 input
    features, and the layers are concatenated in order 0..n_layer-1 (`emb` and `out` are one matrix each).
    `<kind>.qs.hex` has one line per block: 32 int8 values as one 64-hex-digit word with byte 0 in the least
    significant position, the same packing as quant._words. `<kind>.d.hex` has the block's fp16 scale as four
    hex digits. `norm_attn.hex` / `norm_ffn.hex` are the per-layer RMSNorm weights, `norm_out.hex` the final
    one, `rope_cos.hex` / `rope_sin.hex` the RoPE tables for one row per token, `ascale.hex` the attention
    scale 1/sqrt(head_dim), and `tokens.hex` the token ids, all as float32 bit patterns except tokens.
    """
    hp = model.hparams
    flat = out_dir / "flat"
    flat.mkdir(parents=True, exist_ok=True)
    written: dict[str, Any] = {}

    def q8(name: str) -> tuple[np.ndarray, np.ndarray]:
        """(out, blocks, 32) int8 bytes and (out, blocks) fp16 bits; a Q8_0 tensor keeps its own blocks."""
        t = model.tensors.get(name)
        if t is None:
            raise ToolError(f"{model.path.name} has no tensor {name!r}.")
        if getattr(t, "tensor_type", None) == "Q8_0":
            _, d, qs = quant._tensor_blocks(t)
            return np.ascontiguousarray(qs), np.ascontiguousarray(d)
        q, d = quant.quantize_q8_0(model.weight(name))
        return q.view(np.uint8), d.astype(np.uint16)

    def blocks(stem: str, parts: list[tuple[np.ndarray, np.ndarray]]) -> None:
        qs = np.concatenate([p[0] for p in parts], axis=0)
        d = np.concatenate([p[1] for p in parts], axis=0)
        quant.write_blocks_hex(flat / stem, d, qs)
        written[stem] = {"rows": int(qs.shape[0]), "blocks_per_row": int(qs.shape[1])}

    for kind, tensor in FLAT_KINDS:
        blocks(kind, [q8(f"blk.{L}.{tensor}.weight") for L in range(hp.n_layer)])
    blocks("emb", [q8("token_embd.weight")])
    blocks("out", [q8("output.weight")])

    def f32(path: Path, values: Any) -> None:
        _write_hex(path, np.asarray(values, np.float32).reshape(-1))

    f32(flat / "norm_attn.hex", np.concatenate([model.weight(f"blk.{L}.attn_norm.weight") for L in range(hp.n_layer)]))
    f32(flat / "norm_ffn.hex", np.concatenate([model.weight(f"blk.{L}.ffn_norm.weight") for L in range(hp.n_layer)]))
    f32(flat / "norm_out.hex", model.weight("output_norm.weight"))
    cos, sin = hm.rope_tables(max(len(tokens), 1), hp.n_rot, hp.rope_base)
    f32(flat / "rope_cos.hex", cos)
    f32(flat / "rope_sin.hex", sin)
    f32(flat / "ascale.hex", np.float32(1.0 / np.sqrt(hp.head_dim)))
    (flat / "tokens.hex").write_text("".join(f"{t & 0xFFFFFFFF:08x}\n" for t in tokens))

    manifest = {
        "model": model.path.name, "format": "flat model layout", "tokens": tokens,
        "order": "[layer][row][block]; row is an output feature, block a Q8_0 block of 32 input features",
        "blocks": written,
        "norm_attn": hp.n_layer * hp.n_embd, "norm_ffn": hp.n_layer * hp.n_embd, "norm_out": hp.n_embd,
        "rope": list(cos.shape), "head_dim": hp.head_dim,
    }
    (flat / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def split_model_dump(path: Path, out_dir: Path) -> dict[str, int]:
    """Split a model testbench's combined dump into the `<stage>.hex` files `compare` reads.

    Each line is `kind layer pos addr data`: `kind` picks the stage (DUMP_KINDS), `layer` is 0..n_layer-1 for
    the per-layer kinds and ignored for `embd`, `out_norm` and `logits`, `pos` and `addr` place the value, and
    `data` is its float32 bit pattern in hex. Lines may arrive in any order; each stage is written
    position-major, which is the order `compare` expects.
    """
    cells: dict[str, dict[tuple[int, int], str]] = {}
    for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        f = s.split()
        if len(f) != 5:
            raise ToolError(f"{path.name}:{n}: expected `kind layer pos addr data`, got {s!r}.")
        try:
            kind, layer, pos, addr = (int(x) for x in f[:4])
        except ValueError:
            raise ToolError(f"{path.name}:{n}: kind, layer, pos and addr must be integers, got {s!r}.")
        name = DUMP_KINDS.get(kind)
        if name is None:
            raise ToolError(f"{path.name}:{n}: unknown kind {kind}; known: {sorted(DUMP_KINDS)}.")
        if kind not in (0, 9, 10):
            name = f"L{layer}.{name}"
        data = f[4].lower()
        if not 1 <= len(data) <= 8 or any(c not in "0123456789abcdef" for c in data):
            raise ToolError(f"{path.name}:{n}: data must be up to 8 hex digits, got {f[4]!r}.")
        cells.setdefault(name, {})[(pos, addr)] = data.zfill(8)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, c in cells.items():
        (out_dir / f"{name}.hex").write_text("\n".join(c[k] for k in sorted(c)) + "\n")
        counts[name] = len(c)
    return counts


def write_vectors(model: GGUFModel, out_dir: Path, tokens: list[int], n_generate: int,
                  layers: set[int] | None, hex_files: bool, activations: str = "f32") -> dict[str, Any]:
    ref = Reference(model, activations)
    if n_generate:
        tokens = ref.generate(tokens, n_generate)
    stages = ref.forward(tokens, layers)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    hp = model.hparams
    entries = []
    for name, a in stages.items():
        np.save(out_dir / f"{name}.npy", a)
        if hex_files:
            _write_hex(out_dir / f"{name}.hex", a)
        entries.append({"name": name, "shape": list(a.shape)})
    manifest = {
        "model": model.path.name, "activations": activations,
        "format": "float32; .hex = one IEEE-754 word per line, row-major (position, element)",
        "tokens": tokens, "text": model.token_text(tokens), "hparams": {**hp.__dict__, "head_dim": hp.head_dim},
        "stages": entries,
    }
    if activations == "q8_0" and hex_files:
        manifest["matmuls"] = _write_matmul_inputs(ref, stages, out_dir)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def _write_matmul_inputs(ref: Reference, stages: dict[str, np.ndarray], out_dir: Path) -> list[dict[str, Any]]:
    """Hex inputs for each recorded weight matmul: its Q8_0-quantized input and its weight blocks.

    Layouts are documented in quant.py. The output head is included only when every layer is recorded.
    """
    jobs = [(f"L{L}.{o}", f"L{L}.{i}", f"blk.{L}.{w}.weight")
            for L in range(ref.hp.n_layer) if f"L{L}.out" in stages for o, i, w in LAYER_MATMULS]
    if all(f"L{L}.out" in stages for L in range(ref.hp.n_layer)):
        jobs.append(("logits", "out_norm", ref.head))
    done: set[str] = set()
    out = []
    for stage, inp, tensor in jobs:
        if inp not in done:
            q, d = quant.quantize_q8_0(stages[inp])
            quant.write_blocks_hex(out_dir / f"{inp}.q8", d, q.view(np.uint8))
            done.add(inp)
        tt, d, qs = quant.raw_blocks(ref.m.tensors[tensor])
        if d.shape[1] != q.shape[1]:
            raise ToolError(f"{tensor} has {d.shape[1]} Q8_0 blocks per row, but its input {inp} is "
                            f"{stages[inp].shape[-1]} wide and takes {q.shape[1]}: the weights must quantize "
                            "their inputs in the same blocks.")
        if tensor not in done:
            quant.write_blocks_hex(out_dir / "weights" / tensor, d, qs)
            done.add(tensor)
        out.append({"stage": stage, "input": f"{inp}.q8", "weight": f"weights/{tensor}", "type": tt,
                    "rows": int(d.shape[0]), "blocks": int(d.shape[1]), "positions": int(stages[inp].shape[0])})
    return out


def _read_actual(base: Path) -> np.ndarray | None:
    # not with_suffix(): stage names such as "L0.attn_norm" contain dots
    npy, hx = base.parent / f"{base.name}.npy", base.parent / f"{base.name}.hex"
    if npy.is_file():
        return np.load(npy).astype(np.float32).reshape(-1)
    if not hx.is_file():
        return None
    words = []
    for line in hx.read_text().splitlines():
        line = line.split("//")[0]
        for tok in line.split():
            # x/z from the simulator (unknown/undriven) become NaN so they are reported, not crashed on
            words.append(np.nan if re.search(r"[xXzZ]", tok) else int(tok, 16))
    raw = np.array(words, dtype=np.float64)
    out = np.full(raw.shape, np.nan, dtype=np.float32)
    ok = ~np.isnan(raw)
    out[ok] = raw[ok].astype(np.uint32).view(np.float32)
    return out


def compare(vec_dir: Path, actual_dir: Path, rel_tol: float, show: int = 5) -> dict[str, Any]:
    """Compare simulator dumps (<stage>.hex or .npy in actual_dir) against the reference, in pipeline order."""
    mf = vec_dir / "manifest.json"
    if not mf.is_file():
        raise ToolError(f"No test vectors at {vec_dir}. Run make_test_vectors first.")
    manifest = json.loads(mf.read_text())
    head_dim = manifest["hparams"]["head_dim"]
    if not actual_dir.is_dir():
        raise ToolError(f"{actual_dir} does not exist: the testbench should write <stage>.hex files there.")
    results, missing, first_fail = [], [], None
    for st in manifest["stages"]:
        name, (T, width) = st["name"], st["shape"]
        actual = _read_actual(actual_dir / name)
        if actual is None:
            missing.append(name)
            continue
        expected = np.load(vec_dir / f"{name}.npy").reshape(-1)
        r: dict[str, Any] = {"stage": name}
        n = actual.size
        if n > expected.size or n % width:
            r.update(ok=False, problem=f"has {n} values; expected {expected.size} ({T} positions x {width}) or a whole number of positions")
        else:
            if n < expected.size:
                r["positions_compared"] = n // width
            e = expected[:n]
            nan = np.isnan(actual)
            diff = np.where(nan, np.inf, np.abs(actual - e))
            norm_e = float(np.linalg.norm(e)) or 1e-30
            rel = float("inf") if nan.any() else float(np.linalg.norm(actual - e)) / norm_e
            r.update(ok=bool(rel <= rel_tol), rel_err=rel, max_abs_err=float(diff.max()) if n else 0.0)
            if nan.any():
                r["x_or_nan_values"] = int(nan.sum())
            if not nan.any() and n:
                denom = float(np.linalg.norm(actual)) * norm_e
                r["cosine"] = float(actual @ e / denom) if denom else 0.0
            if not r["ok"]:
                worst = []
                for idx in np.argsort(-diff, kind="stable")[:show]:
                    pos, i = divmod(int(idx), width)
                    item = {"position": pos, "index": i, "expected": float(e[idx]), "actual": float(actual[idx])}
                    if name.split(".")[-1] in HEAD_STAGES:
                        item["head"], item["dim"] = divmod(i, head_dim)
                    worst.append(item)
                r["worst"] = worst
        results.append(r)
        if not r["ok"] and first_fail is None:
            first_fail = r
    if not results:
        raise ToolError(f"No stage dumps found in {actual_dir}. Expected files named like {manifest['stages'][0]['name']}.hex")
    passed = sum(r["ok"] for r in results)
    res: dict[str, Any] = {
        "ok": first_fail is None, "rel_tol": rel_tol, "stages_compared": len(results), "stages_passed": passed,
        "stages_missing": len(missing),
        # passing stages are summarised; full detail is for failures
        "results": [r if not r["ok"] else {"stage": r["stage"], "ok": True, "rel_err": r["rel_err"]} for r in results],
    }
    if first_fail:
        res["first_failure"] = first_fail
        res["hint"] = (f"{first_fail['stage']} is the earliest diverging stage; stages before it match, so the bug is "
                       "in the logic producing it (or the reference's input to it).")
    return res
