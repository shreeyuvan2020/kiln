"""Check rmsnorm.v against kiln's hwmath.rmsnorm: generate rows, run Icarus, compare every value.

    python examples/llm-accelerator/check_rmsnorm.py [src-dir]

The reciprocal square root is a Newton iteration seeded from the exponent, so results match to a
few ulps rather than bit-exactly; the pass threshold is a relative error of 1e-6.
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
EPS = 1e-5
TOL = 1e-6


def vectors():
    """(x, w) rows: real-looking activations, wide exponents, tiny and large magnitudes."""
    rng = np.random.default_rng(7)
    f32 = lambda a: np.asarray(a, np.float32)

    rows = []
    # activations after a layer: unit scale, weights around one
    for _ in range(300):
        x = f32(rng.standard_normal(32) * 10.0 ** rng.integers(-6, 7))
        w = f32(rng.standard_normal(32) * 10.0 ** rng.integers(-2, 3))
        rows.append((x, w))
    # one dominant element: the dot is a single product plus small corrections
    for _ in range(60):
        x = f32(rng.standard_normal(32) * 1e-3)
        x[rng.integers(0, 32)] = f32(rng.standard_normal() * 100.0)
        w = f32(rng.standard_normal(32))
        rows.append((x, w))
    # very small and very large rows, where the exponent seed matters
    for scale in (1e-30, 1e-12, 1e12, 1e30):
        for _ in range(10):
            x = f32(rng.standard_normal(32) * scale)
            w = f32(rng.standard_normal(32))
            rows.append((x, w))
    # exact zeros and a constant row
    rows.append((f32(np.zeros(32)), f32(np.ones(32))))
    rows.append((f32(np.ones(32)), f32(np.ones(32))))
    return rows


def hexfile(path, values):
    with open(path, "w") as f:
        for v in np.atleast_1d(values):
            f.write("%08x\n" % int(np.float32(v).view(np.uint32)))


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "rmsnorm.v")]
    tb = HERE / "tb" / "tb_rmsnorm.v"
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(tb), *map(str, rtl)], check=True)

    worst = 0.0
    worst_case = None
    rows = vectors()
    for n, (x, w) in enumerate(rows):
        hexfile(tmp / "x.hex", x)
        hexfile(tmp / "w.hex", w)
        hexfile(tmp / "e.hex", np.float32(EPS))
        subprocess.run(
            ["vvp", str(tmp / "tb.vvp"), f"+x={tmp}/x.hex", f"+w={tmp}/w.hex",
             f"+e={tmp}/e.hex", f"+y={tmp}/y.hex"],
            check=True, capture_output=True,
        )
        y = words(tmp / "y.hex").view(np.float32)
        want = hm.rmsnorm(x, w, EPS).astype(np.float32)
        if len(y) != 32:
            print(f"case {n}: got {len(y)} outputs, expected 32")
            return 1
        # relative error on the values that are not zero, absolute where they are
        denom = np.maximum(np.abs(want), 1e-30)
        err = np.abs(y - want) / denom
        err = np.where(np.isnan(err), np.inf, err)
        e = float(err.max())
        if e > worst:
            worst, worst_case = e, (n, int(err.argmax()), float(y[err.argmax()]), float(want[err.argmax()]))
    print(f"{len(rows)} rows, worst relative error {worst:.3e} (case {worst_case[0]}, element "
          f"{worst_case[1]}: got {worst_case[2]:.9g}, want {worst_case[3]:.9g})")
    ok = worst <= TOL
    print("PASS" if ok else f"FAIL: worst {worst:.3e} > {TOL:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
