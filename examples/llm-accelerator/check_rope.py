"""Check rope.v against kiln's hwmath.rope: generate vectors, run Icarus, compare every value.

    python examples/llm-accelerator/check_rope.py [src-dir]

The unit repeats the reference's operation sequence (two products then one add per output), so every
value should match bit-exactly; the check reports the worst relative error and fails above 1e-6.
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
N_HEAD, HEAD_DIM, N_ROT = 2, 16, 16
TOL = 1e-6


def vectors():
    """(x, cos, sin) rows: the model's real tables plus random angles and magnitudes."""
    rng = np.random.default_rng(21)
    f32 = lambda a: np.asarray(a, np.float32)
    cos, sin = hm.rope_tables(16, N_ROT, 10000.0)
    rows = []
    # real tables at every position, activations like a projection output
    for t in range(16):
        for _ in range(6):
            x = f32(rng.standard_normal(32) * 10.0 ** rng.integers(-4, 5))
            rows.append((x, cos[t], sin[t]))
    # random angles and wide magnitudes, where the products are large or tiny
    for _ in range(200):
        ang = f32(rng.uniform(-np.pi, np.pi, N_ROT // 2))
        x = f32(rng.standard_normal(32) * 10.0 ** rng.integers(-30, 31))
        rows.append((x, f32(np.cos(ang)), f32(np.sin(ang))))
    # exact values: zero, one, a negative pair
    rows.append((f32(np.zeros(32)), cos[0], sin[0]))
    rows.append((f32(np.ones(32)), cos[0], sin[0]))
    rows.append((f32(-np.ones(32)), cos[3], sin[3]))
    return rows


def hexfile(path, values):
    with open(path, "w") as f:
        for v in np.atleast_1d(values):
            f.write("%08x\n" % int(np.float32(v).view(np.uint32)))


def table(cos, sin):
    """The unit's layout: cos for head 0 then head 1, then sin for head 0 then head 1."""
    c = np.tile(np.asarray(cos, np.float32), 2)
    s = np.tile(np.asarray(sin, np.float32), 2)
    return np.concatenate([c, s])


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "rope.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_rope.v"),
                    *map(str, rtl)], check=True)

    worst = 0.0
    worst_case = None
    rows = vectors()
    for n, (x, cos, sin) in enumerate(rows):
        hexfile(tmp / "x.hex", x)
        hexfile(tmp / "t.hex", table(cos, sin))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+x={tmp}/x.hex", f"+t={tmp}/t.hex", f"+y={tmp}/y.hex"],
                       check=True, capture_output=True)
        y = words(tmp / "y.hex").view(np.float32)
        want = hm.rope(np.asarray(x, np.float32)[None], np.asarray(cos, np.float32)[None],
                       np.asarray(sin, np.float32)[None], N_HEAD, HEAD_DIM, N_ROT)[0].astype(np.float32)
        if len(y) != 32:
            print(f"case {n}: got {len(y)} outputs, expected 32")
            return 1
        err = np.abs(y - want) / np.maximum(np.abs(want), 1e-30)
        err = np.where(np.isnan(err), np.inf, err)
        e = float(err.max())
        if e > worst:
            worst, worst_case = e, (n, int(err.argmax()), float(y[err.argmax()]), float(want[err.argmax()]))
    where = "bit-exact" if worst_case is None else (
        f"case {worst_case[0]}, element {worst_case[1]}: got {worst_case[2]:.9g}, want {worst_case[3]:.9g}")
    print(f"{len(rows)} rows, worst relative error {worst:.3e} ({where})")
    ok = worst <= TOL
    print("PASS" if ok else f"FAIL: worst {worst:.3e} > {TOL:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
