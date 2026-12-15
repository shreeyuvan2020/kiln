"""Check silu_mul.v against kiln's hwmath.silu_mul: generate pairs, run Icarus, compare.

    python examples/llm-accelerator/check_silu_mul.py [src-dir]

exp, div and both multiplies are verified units, so results should match bit-for-bit.
Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kiln import hwmath as hm

HERE = Path(__file__).parent


def words(path):
    """Hex words from a dump; x/z become a sentinel so a failing case still counts."""
    out = []
    for s in Path(path).read_text().split():
        try:
            out.append(int(s, 16))
        except ValueError:
            out.append(0xFFFFFFFF)
    return np.array(out, dtype=np.uint32)


def pairs():
    rng = np.random.default_rng(53)
    f32 = lambda a: np.asarray(a, np.float32)
    g = list(f32(rng.standard_normal(300) * 10.0 ** rng.integers(-3, 4)))
    # the gate range a real SwiGLU sees, and the saturating ends
    g += list(f32(rng.uniform(-20, 20, 100)))
    g += [0.0, -0.0, 1.0, -1.0, 20.0, -20.0, 88.0, -88.0, 1e-8, -1e-8, 30.0, -30.0]
    g = np.array(g, np.float32)
    u = f32(rng.standard_normal(len(g)) * 10.0 ** rng.integers(-3, 4, len(g)))
    u[-12:] = 1.0                                  # the special gates with a plain up value
    return g, u


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "fp_div.v", "fp_exp.v", "silu_mul.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_silu_mul.v"),
                    *map(str, rtl)], check=True)

    g, u = pairs()
    for name, arr in (("g.hex", g), ("u.hex", u)):
        with open(tmp / name, "w") as f:
            for x in arr:
                f.write("%08x\n" % int(np.float32(x).view(np.uint32)))
    subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+g={tmp}/g.hex", f"+u={tmp}/u.hex", f"+n={len(g)}",
                    f"+y={tmp}/y.hex"], check=True, capture_output=True)
    got = words(tmp / "y.hex")
    want = np.atleast_1d(hm.silu_mul(g, u).view(np.uint32))
    bad = np.nonzero(got != want)[0]
    for i in bad[:6]:
        print(f"g={g[i]!r} u={u[i]!r}: got {got[i]:08x}, want {want[i]:08x}")
    print(f"{len(g)} pairs, {len(bad)} mismatches")
    print("PASS" if len(bad) == 0 else "FAIL")
    return 0 if len(bad) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
