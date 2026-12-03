"""Random + edge-case vectors for hdl/tb_layer.v; compares every RTL result of hdl/layer_blocks.v with
hwmath bit for bit.

    python tests/layer_vectors.py [seed] [scale]     (tests/test_hdl.py runs a small scale)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

np.seterr(all="ignore")
from vivado_llm import hwmath as hm

HDL = Path(__file__).parents[1] / "hdl"
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
SCALE = int(sys.argv[2]) if len(sys.argv) > 2 else 4
tmp = Path(tempfile.mkdtemp())
failed = False


def rnd(n, lo=-8, hi=8):
    """Random float32s with exponents in [lo, hi), signs mixed, a few zeros."""
    v = rng.choice([-1, 1], n) * rng.uniform(1, 2, n) * np.exp2(rng.integers(lo, hi, n).astype(float))
    v = v.astype(np.float32)
    v[rng.random(n) < 0.03] = 0
    return hm.canon(v)


def u32(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32)


def run(top, words, *, params=(), plus=()):
    """Compile hdl/layer_blocks.v + tb `top`, feed it `words` (uint32), return its output words."""
    exe, inp, out = tmp / f"{top}.vvp", tmp / f"{top}.in", tmp / f"{top}.out"
    subprocess.run(["iverilog", "-g2005", "-I", str(HDL), "-s", top, *[f"-P{top}.{p}" for p in params],
                    "-o", str(exe), str(HDL / "fp32_units.v"), str(HDL / "layer_blocks.v"), str(HDL / "tb_layer.v")],
                   check=True)
    inp.write_text("".join(f"{int(w):08x}\n" for w in words))
    r = subprocess.run(["vvp", "-n", str(exe), f"+IN={inp}", f"+OUT={out}", *plus],
                       capture_output=True, text=True, timeout=900)
    assert "DONE" in r.stdout, r.stdout + r.stderr
    return np.array([int(x, 16) for x in out.read_text().split()], dtype=np.uint64)


def check(name, got, want, shown=()):
    global failed
    want = np.asarray(want)
    want = (want if want.dtype == np.uint32 else u32(want)).astype(np.uint64)
    bad = got.size != want.size or (got != want).any()
    n_bad = int((got != want).sum()) if got.size == want.size else want.size
    print(f"{name:22} {want.size:7} values, {n_bad} mismatches" + (f" (got {got.size})" if got.size != want.size else ""))
    if bad:
        failed = True
        if got.size == want.size:
            for i in np.flatnonzero(got != want)[:6]:
                print(f"   [{i}] inputs {[hex(int(s[i])) for s in shown]} rtl={int(got[i]):08x} want={int(want[i]):08x}")


# ------------------------------------------------------------------ rope_pair
n = 300 * SCALE
x0, x1 = rnd(n, -30, 30), rnd(n, -30, 30)
c, s = rng.uniform(-1, 1, n).astype(np.float32), rng.uniform(-1, 1, n).astype(np.float32)
x1[: n // 8] = x0[: n // 8]; s[: n // 8] = c[: n // 8]                      # y0 cancels exactly
c[n // 8: n // 4], s[n // 8: n // 4] = 1.0, 0.0
x0[n // 4: n // 3], x1[n // 4: n // 3] = rnd(n // 3 - n // 4, -70, -50), rnd(n // 3 - n // 4, -70, -50)  # flush
c, s = hm.canon(c), hm.canon(s)
got = run("tb_rope", np.stack([u32(x0), u32(x1), u32(c), u32(s)], 1).reshape(-1), plus=[f"+N={n}"])
want = np.stack([u32(hm.sub(hm.mul(x0, c), hm.mul(x1, s))), u32(hm.add(hm.mul(x0, s), hm.mul(x1, c)))], 1).reshape(-1)
check("rope_pair", got, want)

# ------------------------------------------------------------------ silu_mul
n = 400 * SCALE
g = np.concatenate([rng.uniform(-20, 20, n // 2), rnd(n // 2, -10, 9)]).astype(np.float32)
g[: n // 50] = 0
u = rnd(n, -20, 20)
g = hm.canon(g)
got = run("tb_silu", np.stack([u32(g), u32(u)], 1).reshape(-1), plus=[f"+N={n}"])
check("silu_mul", got, hm.silu_mul(g, u), (u32(g), u32(u)))

# ------------------------------------------------------------------ dot8_acc
lens = rng.choice([1, 2, 3, 5, 7, 8, 9, 10, 15, 16, 17, 24, 31, 32, 33, 64, 100, 255], 80 * SCALE)
a = np.concatenate([rnd(L, -8, 8) for L in lens]); b = np.concatenate([rnd(L, -8, 8) for L in lens])
words = np.concatenate([[len(lens), a.size], lens, u32(a), u32(b)])
offs = np.concatenate([[0], np.cumsum(lens)])
want = np.array([hm.dot8(a[offs[i]:offs[i + 1]][None], b[offs[i]:offs[i + 1]][None])[0] for i in range(len(lens))])
for gap in (0, 35):
    check(f"dot8_acc gap={gap}%", run("tb_dot8", words, plus=[f"+GAP={gap}"]), want)

# ------------------------------------------------------------------ rmsnorm
for K, AW, eps in ((256, 8, 1e-5), (40, 6, 1e-6)):
    M = 6 * SCALE
    x = (rng.normal(size=(M, K)) * np.exp2(rng.integers(-4, 5, (M, 1)))).astype(np.float32)
    x[1] = 0                                                                  # all zero: sqrt(eps) path
    x[2, ::3] = 0
    x = hm.canon(x)
    w = hm.canon(rng.uniform(-2, 2, K).astype(np.float32))
    params = [f"K={K}", f"AW={AW}", f"KF={int(np.float32(K).view(np.uint32))}", f"EPSF={int(np.float32(eps).view(np.uint32))}"]
    got = run("tb_rmsnorm", np.concatenate([[M], u32(w), u32(x).reshape(-1)]), params=params)
    check(f"rmsnorm K={K}", got, hm.rmsnorm(x, w, eps).reshape(-1))

# ------------------------------------------------------------------ softmax
lens = rng.choice([1, 1, 2, 3, 5, 8, 9, 16, 17, 40, 100, 256], 40 * SCALE)
rows = []
for i, L in enumerate(lens):
    sc = rng.uniform(-30, 30, L) if i % 3 else rng.uniform(-100, 100, L)
    if i % 5 == 0 and L > 2:
        sc[:] = np.round(sc / 8) * 8                                          # many exact ties for the max
    rows.append(hm.canon(sc.astype(np.float32)))


def softmax_ref(s):
    s = s[None]
    e = hm.exp(hm.sub(s, s.max(axis=-1, keepdims=True)))
    return hm.div(e, hm.dot8(e, np.ones_like(e))[..., None])[0]


words = np.concatenate([[len(lens)], lens, *[u32(r) for r in rows]])
check("softmax", run("tb_softmax", words), np.concatenate([softmax_ref(r) for r in rows]))

sys.exit(1 if failed else 0)
