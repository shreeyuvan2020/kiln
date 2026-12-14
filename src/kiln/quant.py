"""Block-quantized arithmetic shared by the reference and the hardware: the hybrid number format.

Matrix-vector products use integer dot products on Q4_0 / Q8_0 weights and Q8_0 activations; every
other step (norms, RoPE, softmax, residuals) stays float32. The contract the RTL implements:

* Activation quantization (llama.cpp's x86 Q8_0), per block of 32 float32 values x, in hwmath float32:
      amax = max|x|;  id = 127 / amax (0 if amax == 0);  q = rint(x * id) (ties to even)
      d = fp16(amax / 127)   (round to nearest even, fp16 subnormals kept)
  That is llama.cpp's AVX2 path (ggml-cpu/arch/x86/quants.c: id = 127/amax, _MM_ROUND_NEAREST). Its
  scalar reference (ggml-quants.c: id = 1/d, roundf) rounds half away from zero, so the two agree on
  real activations and differ by one step only on exact ties.
* Dot product of one output row:  y = fp32( sum_b sumi_b * d_w[b] * d_a[b] ),  sumi_b = sum_j w_j * q_j
  The sum is exact (a wide integer accumulator) and rounded to float32 once, ties to even, so the
  result does not depend on summation order. With fp16 scales value(d) = M * 2^(E - 25) for an
  integer mantissa M (11 bits) and E = max(biased exponent, 1); each term is therefore the integer
  sumi * M_w * M_a shifted left by (E_w + E_a - 2), and y = round(acc * 2^-48).

Hex layouts (one $readmemh word per line, byte j of a block at bits [8j+7:8j]):
  <tensor>.d.hex   fp16 scale per block, row-major (row, block)
  <tensor>.qs.hex  Q4_0: 128-bit word = the 16 GGUF bytes (low nibble = element j, high = j + 16)
                   Q8_0: 256-bit word = 32 int8 values
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ToolError

QK = 32
BLOCK_BYTES = {"Q4_0": 18, "Q8_0": 34}
SCALE_SHIFT = -48  # y = acc * 2^SCALE_SHIFT
_LIMB, _NLIMB = 8, 8  # exact accumulation in base-2^8 limbs: |term| < 2^41 (Q8_0 x Q8_0), shifts 0..58


def raw_blocks(t) -> tuple[str, np.ndarray, np.ndarray]:
    """(type, d bits uint16 (rows, nb), raw qs bytes uint8 (rows, nb, 16 or 32)) of a GGUF tensor."""
    tt = t.tensor_type.name
    if tt not in BLOCK_BYTES:
        raise ToolError(f"{t.name} is {tt}; the hybrid format needs Q4_0 or Q8_0 weights (requantize the model).")
    rows = int(t.shape[1]) if len(t.shape) > 1 else 1
    raw = np.ascontiguousarray(t.data, dtype=np.uint8).reshape(rows, -1, BLOCK_BYTES[tt])
    return tt, raw[..., :2].copy().view("<u2")[..., 0], raw[..., 2:]


def block_values(tt: str, qs: np.ndarray) -> np.ndarray:
    """Signed integer weights (rows, nb, 32): Q4_0 nibbles minus 8, or Q8_0 int8."""
    if tt == "Q8_0":
        return qs.view(np.int8)
    lo, hi = (qs & 0x0F).astype(np.int8) - 8, (qs >> 4).astype(np.int8) - 8
    return np.concatenate([lo, hi], axis=-1)


def quantize_q8_0(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float32 (T, K) -> (q int8 (T, nb, 32), d fp16 bits uint16 (T, nb)), in hardware float32 (hwmath).

    nb = ceil(K / 32) blocks per row; when K is not a multiple of 32 the last block is zero-padded,
    so amax and the dot products see only the real values.
    """
    from . import hwmath as hm

    x = hm.canon(x)
    if x.shape[-1] % QK:
        pad = -x.shape[-1] % QK
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (pad,), dtype=np.float32)], axis=-1)
    xb = x.reshape(x.shape[0], -1, QK)
    amax = np.abs(xb).max(axis=-1)
    d = hm.f2h(hm.div(amax, np.float32(127.0)))
    inv = np.where(amax > 0, hm.div(np.float32(127.0), np.where(amax > 0, amax, np.float32(1.0))), np.float32(0.0))
    q = np.rint(hm.mul(xb, inv[..., None])).astype(np.int8)
    return q, d


def fp16_parts(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fp16 bits -> (signed integer mantissa, effective exponent) with value = M * 2^(E - 25)."""
    bits = bits.astype(np.int64)
    e, f = (bits >> 10) & 31, bits & 1023
    if (e == 31).any():
        raise ToolError("fp16 scale is inf/NaN.")
    m = np.where(e > 0, f | 1024, f)
    return np.where(bits >> 15, -m, m), np.maximum(e, 1)


def _round_f32(acc: int) -> float:
    """Exact integer acc -> float32(acc * 2^SCALE_SHIFT), round to nearest, ties to even."""
    if acc == 0:
        return 0.0
    mag, n = abs(acc), abs(acc).bit_length()
    if n > 24:
        shift = n - 24
        q, rem, half = mag >> shift, mag & ((1 << shift) - 1), 1 << (shift - 1)
        if rem > half or (rem == half and q & 1):
            q += 1
        mag = q << shift
    v = float(np.ldexp(float(mag), SCALE_SHIFT))
    return -v if acc < 0 else v


def matvec_exact(w_vals: np.ndarray, w_d: np.ndarray, a_vals: np.ndarray, a_d: np.ndarray) -> np.ndarray:
    """Exact hybrid product. w: (R, nb, 32) ints + (R, nb) fp16 bits; a: (T, nb, 32) + (T, nb). Returns (T, R) float32."""
    R, nb = w_vals.shape[:2]
    if nb >= 1 << (63 - 41 - (_LIMB - 1)):
        raise ToolError("row too long for the exact reference accumulator.")
    ma, ea = fp16_parts(a_d)
    a_f = a_vals.transpose(1, 2, 0).astype(np.float32)                           # (nb, 32, T)
    out = np.empty((R, a_vals.shape[0]), dtype=np.float32)
    step = max(1, (1 << 22) // (nb * a_vals.shape[0]))                            # bound temporary memory
    for r0 in range(0, R, step):
        wv, wd = w_vals[r0 : r0 + step], w_d[r0 : r0 + step]
        # integer block dot products; float32 matmul is exact here (|sumi| <= 32*127*127 < 2^24)
        sumi = np.matmul(wv.transpose(1, 0, 2).astype(np.float32), a_f).astype(np.int64)   # (nb, r, T)
        mw, ew = fp16_parts(wd)
        term = sumi * mw.T[:, :, None] * ma.T[:, None, :]
        shift = ew.T[:, :, None] + ea.T[:, None, :] - 2                          # 0..58
        hi, lo = shift // _LIMB, shift % _LIMB
        limbs = [np.where(hi == i, term << lo, 0).sum(axis=0).tolist() for i in range(_NLIMB)]
        for r, row in enumerate(zip(*limbs)):
            out[r0 + r] = [_round_f32(sum(v << (_LIMB * i) for i, v in enumerate(vals))) for vals in zip(*row)]
    return out.T.copy()


# ------------------------------------------------------------------- hex files
def _words(raw: np.ndarray) -> list[str]:
    """Rows of bytes -> hex words with byte 0 in the least significant position."""
    n = 2 * raw.shape[-1]
    h = np.ascontiguousarray(raw.reshape(-1, raw.shape[-1])[:, ::-1]).tobytes().hex()
    return [h[i : i + n] for i in range(0, len(h), n)]


def write_blocks_hex(base: Path, d: np.ndarray, qs_bytes: np.ndarray) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{base}.d.hex").write_text("".join(f"{int(v):04x}\n" for v in d.reshape(-1)))
    Path(f"{base}.qs.hex").write_text("\n".join(_words(qs_bytes)) + "\n")
