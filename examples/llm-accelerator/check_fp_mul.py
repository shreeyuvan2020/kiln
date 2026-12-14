"""Check fp_mul against kiln's hwmath: generate vectors, run Icarus, compare every result.

    python examples/llm-accelerator/check_fp_mul.py

Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kiln import hwmath as hm

HERE = Path(__file__).parent


def vectors():
    """(a, b) float32 pairs: normal products, ties, subnormals, underflow, overflow, real activations."""
    rng = np.random.default_rng(7)
    f32 = lambda x: x.astype(np.float32)

    normal = f32(rng.standard_normal((900, 2)) * 10.0 ** rng.integers(-8, 9, (900, 2)))
    # exact ties: mantissas chosen so a*b lands on x.5 in the 24-bit product
    ties = f32(rng.integers(-(1 << 23), 1 << 23, (300, 2)) * 2.0 ** rng.integers(-20, 20, (300, 2)))
    subnormal = np.array([[0x92000000, 0x8a800000], [0x00c00000, 0x00a00000], [0x00000001, 0x3f800000],
                          [0x807fffff, 0x40000000]], dtype=np.uint32).view(np.float32).repeat(64, axis=0)
    underflow = f32(rng.standard_normal((300, 2)) * 1e-30)
    overflow = f32(rng.standard_normal((300, 2)) * 1e30)
    powers = f32(np.sign(rng.standard_normal((256, 2))) * 2.0 ** rng.integers(-126, 128, (256, 2)))
    x = np.concatenate([normal, ties, subnormal, underflow, overflow, powers]).astype(np.float32)
    x[0] = [0x40c3eda0, 0xc0f55806]          # the case that exposed the rounding bug: product c23bc5c8
    return x


def main():
    rtl = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src" / "fp_mul.v"
    x = vectors()
    n = len(x)
    got = hm.mul(x[:, 0], x[:, 1])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "vec.hex").write_text("".join(f"{int(a.view(np.uint32)):08x}{int(b.view(np.uint32)):08x}\n" for a, b in x))
        subprocess.run(["iverilog", "-g2012", f"-DNVEC={n}", "-o", "sim",
                        str(rtl), str(HERE / "tb" / "tb_fp_mul.v")], cwd=d, check=True)
        out = subprocess.run([str(d / "sim")], cwd=d, capture_output=True, text=True, check=True).stdout
        dump = [int(w, 16) for w in (d / "dump.hex").read_text().split()]
    if len(dump) < n:
        sys.exit(f"FAIL: dump has {len(dump)} cycles, expected at least {n}")
    want = [int(w) for w in got.view(np.uint32)]
    hits = [k for k in range(9) if all(dump[i + k] == want[i] for i in range(n))]
    if len(hits) != 1:
        best = min(range(9), key=lambda k: sum(dump[i + k] != want[i] for i in range(n)))
        bad = [i for i in range(n) if dump[i + best] != want[i]][:5]
        print(f"FAIL: latency candidates {hits}; at offset {best}, {len(bad)}+ mismatches")
        for i in bad:
            print(f"  {int(x[i,0].view(np.uint32)):08x} x {int(x[i,1].view(np.uint32)):08x}: "
                  f"got {dump[i+best]:08x} want {want[i]:08x}")
        sys.exit(1)
    print(f"PASS fp_mul: {n} vectors match hwmath, latency {hits[0]}")
    print(out.strip().splitlines()[0] if out.strip() else "")


if __name__ == "__main__":
    main()
