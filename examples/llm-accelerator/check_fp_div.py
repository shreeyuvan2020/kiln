"""Check fp_div against kiln's hwmath: generate vectors, run Icarus, compare every result.

    python examples/llm-accelerator/check_fp_div.py [rtl-file]

Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.

The divider takes one vector at a time (start/done), so its dump has one line per vector and there is no
pipeline offset to search: line i must be the quotient of vector i.
"""
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from kiln import hwmath as hm

HERE = Path(__file__).parent


def vectors():
    rng = np.random.default_rng(11)
    f32 = lambda x: np.asarray(x, np.float32)

    normal = f32(rng.standard_normal((800, 2)) * 10.0 ** rng.integers(-10, 11, (800, 2)))
    normal[:, 1] = np.where(normal[:, 1] == 0, np.float32(1.0), normal[:, 1])

    # Near-ties: an exact halfway quotient is impossible for two normalized operands (it would need the
    # 25-bit odd significand m to satisfy A = m*B with A, B both < 2^24), so instead aim at a halfway
    # target m*2^k and round the dividend to float32. The quotient then sits within one ulp of the tie,
    # which is where the guard and sticky bits disagree and a wrong rounder shows up.
    near = []
    for _ in range(400):
        b = np.float32(rng.standard_normal() * 10.0 ** rng.integers(-4, 5))
        if b == 0 or not np.isfinite(b):
            continue
        m = int(rng.integers(2 ** 24, 2 ** 25)) | 1
        target = float(Fraction(m) * Fraction(2) ** int(rng.integers(-60, 60)))
        a = np.float32(target * float(b))
        if a != 0 and np.isfinite(a) and abs(a) < 3.4e38:
            near.append((a, b))
    ties = f32(np.array(near))

    subnormal = np.array([[0x00c00000, 0x3f800000], [0x00000001, 0x40000000],
                          [0x007fffff, 0x3f000000], [0x80000001, 0x3f800000]],
                         dtype=np.uint32).view(np.float32).repeat(32, axis=0)
    underflow = f32(np.column_stack([rng.standard_normal(200) * 1e-30,
                                     rng.standard_normal(200) * 1e10 + 1e11]))
    overflow = f32(np.column_stack([rng.standard_normal(200) * 1e30,
                                    rng.standard_normal(200) * 1e-10 + 1e-10]))
    powers = f32(np.column_stack([np.sign(rng.standard_normal(200)) * 2.0 ** rng.integers(-126, 128, 200),
                                  np.sign(rng.standard_normal(200)) * 2.0 ** rng.integers(-126, 128, 200)]))
    # quotients the layer actually forms: an activation over 127 (Q8_0), 1/sqrt, softmax normalisation
    acts = f32(rng.standard_normal((120, 2)) * 3.0)
    acts[:, 1] = 127.0
    third = f32(np.column_stack([rng.standard_normal(120) * 4.0, np.full(120, 3.0)]))

    x = np.concatenate([normal, ties, subnormal, underflow, overflow, powers, acts, third]).astype(np.float32)
    x[0] = [0x40c3eda0, 0x3f800000]
    return x


def main():
    rtl = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src" / "fp_div.v"
    x = vectors()
    n = len(x)
    got = hm.div(x[:, 0], x[:, 1])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "vec.hex").write_text("".join(f"{int(a.view(np.uint32)):08x}{int(b.view(np.uint32)):08x}\n"
                                          for a, b in x))
        subprocess.run(["iverilog", "-g2012", f"-DNVEC={n}", "-o", "sim",
                        str(rtl), str(HERE / "tb" / "tb_fp_div.v")], cwd=d, check=True)
        out = subprocess.run([str(d / "sim")], cwd=d, capture_output=True, text=True, check=True).stdout
        dump = [int(w, 16) for w in (d / "dump.hex").read_text().split()]
    if len(dump) != n:
        sys.exit(f"FAIL: dump has {len(dump)} results, expected {n}")
    want = [int(w) for w in got.view(np.uint32)]
    bad = [i for i in range(n) if dump[i] != want[i]]
    if bad:
        print(f"FAIL: {len(bad)} of {n} vectors differ")
        for i in bad[:5]:
            print(f"  {int(x[i,0].view(np.uint32)):08x} / {int(x[i,1].view(np.uint32)):08x}: "
                  f"got {dump[i]:08x} want {want[i]:08x}")
        sys.exit(1)
    print(f"PASS fp_div: {n} vectors match hwmath")
    print(out.strip().splitlines()[0] if out.strip() else "")


if __name__ == "__main__":
    main()
