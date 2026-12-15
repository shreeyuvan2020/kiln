"""Check fp_exp against kiln's hwmath.exp: generate values, run Icarus, compare every result.

    python examples/llm-accelerator/check_exp.py [src-dir]

hwmath.exp is a fixed float32 operation sequence, so this unit repeats it and should match
bit-for-bit; any mismatch is printed with its bits.
Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

def words(path):
    """Hex words from a dump; x/z (a DUT that overflowed) become a sentinel so the count survives."""
    out = []
    for s in Path(path).read_text().split():
        try:
            out.append(int(s, 16))
        except ValueError:
            out.append(0xFFFFFFFF)
    return np.array(out, dtype=np.uint32)

from kiln import hwmath as hm

HERE = Path(__file__).parent


def values():
    rng = np.random.default_rng(5)
    f32 = lambda a: np.asarray(a, np.float32)
    v = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 88.72283905206835, 88.72283905206835 + 1e-5,
         -87.33654475055310, -87.33654475055310 - 1e-5, 88.0, -88.0, -87.0, -1e-30, 1e-30,
         0.6931471805599453, -0.6931471805599453]
    # softmax-like arguments: differences of scores, mostly small negatives
    v += list(f32(-np.abs(rng.standard_normal(400)) * rng.choice([0.5, 2.0, 10.0, 40.0], 400)))
    # the whole representable range that does not clamp
    v += list(f32(rng.uniform(-87.0, 88.0, 400)))
    # random bit patterns in the normal range, where the reduction is least forgiving
    bits = rng.integers(0x00000000, 0x42b17218, 400, dtype=np.uint32)
    v += list(bits.view(np.float32))
    return f32(v)


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "fp_exp.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_fp_exp.v"),
                    *map(str, rtl)], check=True)

    xs = values()
    with open(tmp / "x.hex", "w") as f:
        for x in xs:
            f.write("%08x\n" % int(np.float32(x).view(np.uint32)))
    subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+x={tmp}/x.hex", f"+n={len(xs)}", f"+y={tmp}/y.hex"],
                   check=True, capture_output=True)
    got = words(tmp / "y.hex")
    want = hm.exp(xs).view(np.uint32)
    bad = np.nonzero(got != want)[0]
    for i in bad[:8]:
        print(f"x={xs[i]!r} ({int(np.float32(xs[i]).view(np.uint32)):08x}): "
              f"got {got[i]:08x} ({got[i:i+1].view(np.float32)[0]!r}), "
              f"want {want[i]:08x} ({want[i:i+1].view(np.float32)[0]!r})")
    print(f"{len(xs)} values, {len(bad)} mismatches")
    print("PASS" if len(bad) == 0 else "FAIL")
    return 0 if len(bad) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
