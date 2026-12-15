"""Check fp_add against kiln's hwmath: generate vectors, run Icarus, compare every result.

    python examples/llm-accelerator/check_fp_add.py [rtl-file]

Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kiln import hwmath as hm

HERE = Path(__file__).parent


def pairs(*words):
    """(a, b) bit patterns -> float32 pairs, one row each."""
    a = np.array(words, dtype=np.uint32).reshape(-1, 2)
    return a.view(np.float32)


def vectors():
    """(a, b) pairs: wide exponent spread, exact and near cancellation, ties, subnormals, saturation."""
    rng = np.random.default_rng(13)
    f32 = lambda x: np.asarray(x, np.float32)

    normal = f32(rng.standard_normal((900, 2)) * 10.0 ** rng.integers(-30, 31, (900, 2)))

    # near cancellation: x plus -(x + a little), where the remainder needs the sticky bits
    base = np.ascontiguousarray(f32(np.sign(rng.standard_normal((300, 1))) * 2.0 ** rng.integers(-40, 41, (300, 1))))
    pert = f32(base * rng.standard_normal((300, 1)) * 2.0 ** rng.integers(-26, -18, (300, 1)))
    close = np.concatenate([base, -(base + pert)], axis=1)

    # exact cancellation and one- and two-ulp differences, where a lost bit shows up
    b32 = base.view(np.uint32)
    cancel = np.concatenate([base, -base], axis=1)
    one_ulp = np.concatenate([base, -(b32 + 1).view(np.float32)], axis=1)
    two_ulp = np.concatenate([base, -(b32 + 2).view(np.float32)], axis=1)

    # exact ties at 24 bits: 1.0 + 2^-24 keeps an even mantissa, 1.0 + 3*2^-25 an odd one
    ties = pairs(0x3f800000, 0x33800000, 0x3f800000, 0xb3800000,
                 0x3f800000, 0x33c00000, 0x3f800000, 0xb3c00000,
                 0x40000000, 0x34000000, 0x40000000, 0x34400000,
                 0xbf800000, 0xb3800000, 0xbf800000, 0x33c00000)

    # subnormal operands read as zero; tiny results flush; MAXF + MAXF saturates
    special = pairs(0x00000001, 0x3f800000, 0x807fffff, 0x40000000,
                    0x3f800000, 0x00000001, 0x7f7fffff, 0x7f7fffff,
                    0xff7fffff, 0xff7fffff, 0x7f7fffff, 0xff7fffff,
                    0x00000000, 0x80000000, 0x80000000, 0x80000000,
                    0x00800000, 0x80800000, 0x00800001, 0x80800000,
                    0x00800000, 0x00000001, 0x7f000000, 0x7f000000,
                    0x3f800000, 0x00000000, 0xbf800000, 0x00000000)

    # far-apart exponents: the smaller operand is only sticky
    far = pairs(0x3f800000, 0x2f800000, 0x3f800000, 0xaf800000,
                0x3f800000, 0x0d800000, 0x40000000, 0x80000001)

    # sticky decides a tie: 1 + 2^-25*(1+2^-23) is exactly half an ulp plus 2^-48, so dropping the
    # bits shifted out during alignment rounds it down instead of up
    sticky = pairs(0x3f800000, 0x33000001, 0x3f800000, 0x33000003,
                   0x3fc00000, 0x33800001, 0x3fc00000, 0x33800003,
                   0x40000000, 0x34000001, 0xbf800000, 0x33000001,
                   0x3f800000, 0x33000002, 0x3f000000, 0x32c00001)

    # real activation pairs and their sums, where a layer's residual add lands
    acts = f32(rng.standard_normal((300, 2)) * 3.0)
    acts[:, 1] = -acts[:, 1] * 0.4

    x = np.concatenate([normal, close, cancel, one_ulp, two_ulp, ties, sticky, special, far, acts])
    return x.astype(np.float32)


def main():
    rtl = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src" / "fp_add.v"
    x = vectors()
    n = len(x)
    got = hm.add(x[:, 0], x[:, 1])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "vec.hex").write_text("".join(f"{int(a.view(np.uint32)):08x}{int(b.view(np.uint32)):08x}\n"
                                          for a, b in x))
        subprocess.run(["iverilog", "-g2012", f"-DNVEC={n}", "-o", "sim",
                        str(rtl), str(HERE / "tb" / "tb_fp_add.v")], cwd=d, check=True)
        out = subprocess.run([str(d / "sim")], cwd=d, capture_output=True, text=True, check=True).stdout
        dump = [int(w, 16) for w in (d / "dump.hex").read_text().split()]
    if len(dump) < n:
        sys.exit(f"FAIL: dump has {len(dump)} cycles, expected at least {n}")
    want = [int(w) for w in got.view(np.uint32)]
    hits = [k for k in range(9) if all(dump[i + k] == want[i] for i in range(n))]
    if len(hits) != 1:
        best = min(range(9), key=lambda k: sum(dump[i + k] != want[i] for i in range(n)))
        bad = [i for i in range(n) if dump[i + best] != want[i]]
        print(f"FAIL: latency candidates {hits}; at offset {best}, {len(bad)} of {n} differ")
        for i in bad[:6]:
            print(f"  {int(x[i,0].view(np.uint32)):08x} + {int(x[i,1].view(np.uint32)):08x}: "
                  f"got {dump[i+best]:08x} want {want[i]:08x}")
        sys.exit(1)
    print(f"PASS fp_add: {n} vectors match hwmath, latency {hits[0]}")
    print(out.strip().splitlines()[0] if out.strip() else "")


if __name__ == "__main__":
    main()
