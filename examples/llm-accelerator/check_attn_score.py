"""Check attn_score.v against hwmath.mul(hwmath.dot8(q, k), scale), as hwmath.attention computes it.

    python examples/llm-accelerator/check_attn_score.py [src-dir]

The unit repeats dot8's lane order and folds, so results should be exact.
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


def cases():
    rng = np.random.default_rng(43)
    f32 = lambda a: np.asarray(a, np.float32)
    out = []
    for _ in range(30):
        out.append((f32(rng.standard_normal(16) * 10.0 ** rng.integers(-6, 7)),
                    f32(rng.standard_normal(16) * 10.0 ** rng.integers(-6, 7)),
                    np.float32(1.0 / 4.0)))
    # the scale a real model uses (1/sqrt(head_dim)) and a wide one
    for sc in (0.25, 0.125, 1.0, 100.0, 1e-6):
        out.append((f32(rng.standard_normal(16)), f32(rng.standard_normal(16)), np.float32(sc)))
    # one large product among small ones, where the lane order matters
    q = f32(rng.standard_normal(16) * 1e-3); q[3] = 500.0
    out.append((q, f32(rng.standard_normal(16)), np.float32(0.25)))
    out.append((f32(np.ones(16)), f32(np.ones(16)), np.float32(0.25)))
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "attn_score.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_attn_score.v"),
                    *map(str, rtl)], check=True)

    bad_total = 0
    worst = (0.0, None)
    cs = cases()
    for n, (q, k, sc) in enumerate(cs):
        for name, arr in (("q.hex", q), ("k.hex", k), ("s.hex", np.atleast_1d(sc))):
            with open(tmp / name, "w") as f:
                for x in arr:
                    f.write("%08x\n" % int(np.float32(x).view(np.uint32)))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+q={tmp}/q.hex", f"+k={tmp}/k.hex",
                        f"+s={tmp}/s.hex", f"+o={tmp}/o.hex"], check=True, capture_output=True)
        got = words(tmp / "o.hex")
        want = np.atleast_1d(hm.mul(hm.dot8(q, k), np.float32(sc)).view(np.uint32))
        if len(got) != 1:
            print(f"case {n}: got {len(got)} outputs, expected 1")
            return 1
        if got[0] != want:
            bad_total += 1
            rel = abs(float(got.view(np.float32)[0]) - float(want.view(np.float32)[0])) / max(
                abs(float(want.view(np.float32)[0])), 1e-30)
            if np.isnan(rel):
                rel = np.inf
            if rel > worst[0]:
                worst = (rel, n)
            print(f"case {n}: got {got[0]:08x} ({got.view(np.float32)[0]!r}), "
                  f"want {want[0]:08x} ({want.view(np.float32)[0]!r})")
    print(f"{len(cs)} cases, {bad_total} mismatches, worst relative error {worst[0]:.3e} (case {worst[1]})")
    print("PASS" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
