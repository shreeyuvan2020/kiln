"""Hardware float32 arithmetic: exactly what the hardware should compute (the golden model for RTL), in NumPy.

Every float operation of the hardware is IEEE-754 binary32 with round-to-nearest-even, plus three
simplifications that keep the circuits small:

* flush to zero: subnormal inputs read as zero, and a result whose rounded value (rounded with an
  unbounded exponent) is below 2^-126 becomes zero;
* every zero is +0;
* overflow saturates to +-FLT_MAX instead of infinity.

Inputs are never inf or NaN; x/0 and sqrt(x < 0) are undefined. exp, dot8, rmsnorm, softmax
attention, silu_mul and rope are fixed sequences of these operations, so the reference
(reference.py, activations="q8_0"), the VPU program simulator (vpu.py) and the RTL agree bit for bit.

Implementation: float32 operands are exact in float64; +, -, *, / and sqrt in float64 are exact or
round innocuously before the final rounding to 24 bits (53 >= 2*24 + 2), so rounding the float64
result once more gives the correctly rounded float32 result.
"""
from __future__ import annotations

import numpy as np

F32 = np.float32
MAXF = float(np.finfo(np.float32).max)
TINY = 2.0 ** -126

# exp: Cephes expf (range reduction by ln 2 in two parts, degree-5 polynomial), ~1 ulp
LOG2E = F32(1.44269504088896341)
EXP_C1 = F32(0.693359375)
EXP_C2 = F32(-2.12194440e-4)
EXP_P = tuple(F32(c) for c in (1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1))
EXP_HI = F32(88.72283905206835)    # above: FLT_MAX
EXP_LO = F32(-87.33654475055310)   # below: 0 (exp would be subnormal)


def _round(v) -> np.ndarray:
    """float64 values -> float32: round to 24 bits (unbounded exponent), flush, saturate, +0."""
    v = np.asarray(v, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        m, e = np.frexp(v)
        r = np.ldexp(m.astype(np.float32).astype(np.float64), e)
        r = np.where(np.abs(r) < TINY, 0.0, r)
        r = np.clip(r, -MAXF, MAXF)
    return r.astype(np.float32)


def canon(x) -> np.ndarray:
    """What the hardware reads: float32 with subnormals flushed and -0 as +0."""
    return _round(np.asarray(x, dtype=np.float32))


def _d(x) -> np.ndarray:
    return canon(x).astype(np.float64)


def add(a, b):
    return _round(_d(a) + _d(b))


def sub(a, b):
    return _round(_d(a) - _d(b))


def mul(a, b):
    return _round(_d(a) * _d(b))


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _round(_d(a) / _d(b))


def sqrt(a):
    with np.errstate(invalid="ignore"):
        return _round(np.sqrt(_d(a)))


def ldexp(y, n):
    """y * 2^n (exact, then flushed / saturated)."""
    with np.errstate(over="ignore"):
        return _round(_d(y) * np.exp2(np.asarray(n, dtype=np.float64)))


def f2h(x) -> np.ndarray:
    """float32 -> fp16 bits, round to nearest even (fp16 subnormals kept), saturating at 65504."""
    with np.errstate(over="ignore"):
        h = canon(x).astype(np.float16)
    h = np.where(np.isinf(h), np.copysign(np.float16(65504.0), h), h)
    return np.where(h == 0, np.float16(0.0), h).astype(np.float16).view(np.uint16)   # +0 only


def exp(x):
    x = canon(x)
    with np.errstate(over="ignore", invalid="ignore"):
        n = np.floor(add(mul(x, LOG2E), F32(0.5)))           # integer as float32
        r = sub(x, mul(n, EXP_C1))
        r = sub(r, mul(n, EXP_C2))
        z = mul(r, r)
        y = np.full(r.shape, EXP_P[0], dtype=np.float32)
        for c in EXP_P[1:]:
            y = add(mul(y, r), c)
        y = add(add(mul(y, z), r), F32(1.0))
        out = ldexp(y, np.clip(n, -1000, 1000))
    return np.where(x > EXP_HI, F32(MAXF), np.where(x < EXP_LO, F32(0.0), out)).astype(np.float32)


def dot8(a, b):
    """Sum over the last axis of a*b: 8 lane partial sums (element i into lane i % 8, from +0),
    then ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)). The hardware reduction does exactly this."""
    p = mul(a, b)
    s = np.zeros(p.shape[:-1] + (8,), dtype=np.float32)
    for i in range(0, p.shape[-1], 8):
        c = p[..., i : i + 8]
        s[..., : c.shape[-1]] = add(s[..., : c.shape[-1]], c)
    l = [s[..., i] for i in range(8)]
    return add(add(add(l[0], l[1]), add(l[2], l[3])), add(add(l[4], l[5]), add(l[6], l[7])))


def rmsnorm(x, w, eps: float):
    """y = (x * 1/sqrt(dot8(x, x)/K + eps)) * w, per row."""
    x = canon(x)
    mean = div(dot8(x, x), F32(x.shape[-1]))
    r = div(F32(1.0), sqrt(add(mean, F32(eps))))
    return mul(mul(x, r[..., None]), w)


def silu_mul(g, u):
    """(g / (1 + exp(0 - g))) * u."""
    return mul(div(g, add(F32(1.0), exp(sub(F32(0.0), g)))), u)


def rope_tables(n_pos: int, n_rot: int, base: float) -> tuple[np.ndarray, np.ndarray]:
    """cos / sin of position * base^(-2i/n_rot), (n_pos, n_rot/2) float32: precomputed constants."""
    i = np.arange(n_rot // 2, dtype=np.float64)
    theta = np.arange(n_pos, dtype=np.float64)[:, None] * base ** (-2.0 * i / n_rot)
    return np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)


def rope(x, cos, sin, n_heads: int, head_dim: int, n_rot: int):
    """llama.cpp "norm" mode on (T, n_heads*head_dim): pairs (2i, 2i+1) of each head's first n_rot dims."""
    T = x.shape[0]
    x = canon(x).reshape(T, n_heads, head_dim).copy()
    c, s = cos[:T, None, :], sin[:T, None, :]
    x0, x1 = x[..., 0:n_rot:2].copy(), x[..., 1:n_rot:2].copy()
    x[..., 0:n_rot:2] = sub(mul(x0, c), mul(x1, s))
    x[..., 1:n_rot:2] = add(mul(x0, s), mul(x1, c))
    return x.reshape(T, n_heads * head_dim)


def attention(q, k, v, n_head: int, n_head_kv: int, head_dim: int, scale):
    """Causal attention for all positions. q (T, n_head*hd), k/v (T, n_head_kv*hd).

    Per head and query position t, over keys j <= t:
      s_j = dot8(q, k_j) * scale;  e_j = exp(s_j - max s);  p_j = e_j / dot8(e, 1);  o_d = dot8(p, v[:, d])
    """
    T, hd, group = q.shape[0], head_dim, n_head // n_head_kv
    qh = canon(q).reshape(T, n_head, hd).transpose(1, 0, 2)                       # (H, T, hd)
    kh = np.repeat(canon(k).reshape(T, n_head_kv, hd).transpose(1, 0, 2), group, axis=0)
    vh = np.repeat(canon(v).reshape(T, n_head_kv, hd).transpose(1, 0, 2), group, axis=0)
    causal = np.tril(np.ones((T, T), dtype=bool))
    s = mul(dot8(qh[:, :, None, :], kh[:, None, :, :]), scale)                    # (H, T, T)
    m = np.where(causal, s, -np.inf).max(axis=-1, keepdims=True)
    e = np.where(causal, exp(sub(s, m)), F32(0.0))                                 # zeros add exactly nothing
    p = div(e, dot8(e, np.ones_like(e))[..., None])
    o = dot8(p[:, :, None, :], vh.transpose(0, 2, 1)[:, None, :, :])               # (H, T, hd)
    return o.transpose(1, 0, 2).reshape(T, n_head * hd)
