"""Random + edge-case vectors for hdl/tb_fp32.v; compares every RTL result with hwmath bit for bit.

    python tests/fp32_vectors.py [seed] [cases_per_group]     (tests/test_hdl.py runs a small seed)
"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np

np.seterr(all="ignore")
from vivado_llm import hwmath as hm

HDL = Path(__file__).parents[1] / "hdl"
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 4000


def rnd(n, lo=-130, hi=128):
    v = rng.choice([-1, 1], n) * rng.uniform(1, 2, n) * np.exp2(rng.integers(lo, hi, n).astype(float))
    v = v.astype(np.float32)
    bits = v.view(np.uint32)
    special = rng.random(n)
    bits = np.where(special < 0.03, 0, bits)                                   # zero
    bits = np.where((special > 0.03) & (special < 0.05), rng.integers(1, 1 << 23, n), bits)  # subnormal
    bits = np.where((special > 0.05) & (special < 0.07), 0x7F7FFFFF, bits)
    return bits.astype(np.uint32).view(np.float32)


cases = []
def add_cases(op, a, b):
    cases.append((np.full(a.size, op), hm.canon(a), hm.canon(b)))

a = rnd(PER); b = rnd(PER)
near = (a * (1 + rng.integers(-4, 5, PER) * 2.0**-23)).astype(np.float32)
for op in (0, 1):
    add_cases(op, a, b); add_cases(op, a, near)
    add_cases(op, a, (a * np.exp2(rng.integers(-30, 30, PER).astype(float))).astype(np.float32))
add_cases(2, a, b)
add_cases(2, rnd(PER, -70, -50), rnd(PER, -80, -60))                            # flush region
add_cases(3, a, b); add_cases(3, a, a)
add_cases(4, rnd(PER, -30, 18), b)
add_cases(5, rng.uniform(-200, 200, PER).astype(np.float32), b)
add_cases(5, (rng.integers(-200, 200, PER) + 0.5).astype(np.float32), b)        # ties
add_cases(6, rng.uniform(-20000, 20000, PER).astype(np.float32), b)
add_cases(6, rng.uniform(-3, 3, PER).astype(np.float32), b)
nz = lambda x: np.where(hm.canon(x) == 0, np.float32(1.5), x)
add_cases(7, a, nz(b)); add_cases(7, rnd(PER, -60, 60), nz(rnd(PER, -60, 60)))
add_cases(8, np.abs(a), b)
add_cases(9, rng.uniform(-100, 100, PER).astype(np.float32), b)
add_cases(9, rng.uniform(-1, 1, PER).astype(np.float32), b)

op = np.concatenate([c[0] for c in cases]).astype(int)
A = np.concatenate([c[1] for c in cases]); B = np.concatenate([c[2] for c in cases])
f = lambda x: x.astype(np.float32)
u = lambda x: np.asarray(x).astype(np.float32).view(np.uint32)
exp_ = np.zeros(op.size, dtype=np.uint64)
for k, fn in {0: lambda: u(hm.add(A, B)), 1: lambda: u(hm.sub(A, B)), 2: lambda: u(hm.mul(A, B)),
              3: lambda: (A > B).astype(np.uint32),
              4: lambda: hm.f2h(A).astype(np.uint32),
              5: lambda: (np.rint(A).astype(np.int64) & 0x3FF).astype(np.uint32),
              6: lambda: (np.clip(np.floor(A), -16384, 16383).astype(np.int64) & 0xFFFF).astype(np.uint32),
              7: lambda: u(hm.div(A, B)), 8: lambda: u(hm.sqrt(A)), 9: lambda: u(hm.exp(A))}.items():
    m = op == k
    with np.errstate(all="ignore"):
        exp_[m] = fn()[m]

d = Path(tempfile.mkdtemp())
(d / "in.txt").write_text("".join(f"{o:x} {x:08x} {y:08x}\n" for o, x, y in zip(op, A.view(np.uint32), B.view(np.uint32))))
subprocess.run(["iverilog", "-g2005", "-I", str(HDL), "-o", str(d / "tb.vvp"), str(HDL / "fp32_units.v"), str(HDL / "tb_fp32.v")], check=True)
r = subprocess.run(["vvp", "-n", str(d / "tb.vvp"), f"+N={op.size}", f"+IN={d/'in.txt'}", f"+OUT={d/'out.txt'}"], capture_output=True, text=True)
assert "DONE" in r.stdout, r.stdout
got = np.array([int(x, 16) for x in (d / "out.txt").read_text().split()], dtype=np.uint64)
names = "add sub mul gt f2h rint floor div sqrt exp".split()
bad = got != exp_
for k, nm in enumerate(names):
    m = op == k
    print(f"{nm:6} {int(m.sum()):6} cases, {int((bad & m).sum())} mismatches")
for i in np.flatnonzero(bad)[:12]:
    print(f"  {names[op[i]]} a={A.view(np.uint32)[i]:08x} ({A[i]!r}) b={B.view(np.uint32)[i]:08x} ({B[i]!r}) rtl={int(got[i]):08x} want={int(exp_[i]):08x}")
sys.exit(1 if bad.any() else 0)
