"""Check softmax.v against the reference sequence in kiln.hwmath (max, exp, dot8, div).

    python examples/llm-accelerator/check_softmax.py [src-dir]

Every step is a verified unit repeating the reference's float32 operation, so results should match
bit-for-bit; mismatches are printed with their scores.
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


def cases():
    rng = np.random.default_rng(31)
    f32 = lambda a: np.asarray(a, np.float32)
    out = []
    for n in range(1, 17):
        out.append(f32(rng.standard_normal(n) * 2.0))                       # attention-like scores
        out.append(f32(rng.standard_normal(n) * 30.0))                      # a wide spread
        out.append(f32(np.full(n, 1.5)))                                    # all equal
        v = np.zeros(n, np.float32)
        v[rng.integers(0, n)] = 20.0
        out.append(f32(v))                                                  # one dominant key
        out.append(f32(-np.abs(rng.standard_normal(n)) * 80.0))             # all far negative
    return out


def want(sc):
    m = sc.max()
    e = hm.exp(hm.sub(sc, m))
    return hm.div(e, hm.dot8(e, np.ones_like(e)))


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "fp_div.v", "fp_exp.v", "softmax.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_softmax.v"),
                    *map(str, rtl)], check=True)

    bad_total = 0
    worst = (0.0, None)
    cases_ = cases()
    for n, sc in enumerate(cases_):
        with open(tmp / "s.hex", "w") as f:
            for v in sc:
                f.write("%08x\n" % int(np.float32(v).view(np.uint32)))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+s={tmp}/s.hex", f"+n={len(sc)}", f"+p={tmp}/p.hex"],
                       check=True, capture_output=True)
        got = words(tmp / "p.hex")
        exp = want(sc).view(np.uint32)
        if len(got) != len(sc):
            print(f"case {n}: got {len(got)} outputs, expected {len(sc)}")
            return 1
        bad = np.nonzero(got != exp)[0]
        bad_total += len(bad)
        rel = np.abs(got.view(np.float32) - exp.view(np.float32)) / np.maximum(np.abs(exp.view(np.float32)), 1e-30)
        rel = np.where(np.isnan(rel), np.inf, rel)   # a sentinel word must not read as zero error
        if float(rel.max()) > worst[0]:
            worst = (float(rel.max()), n)
        if len(bad):
            print(f"case {n} (n={len(sc)}): {len(bad)} mismatches, first at {bad[0]}: "
                  f"got {got[bad[0]]:08x}, want {exp[bad[0]]:08x}")
    print(f"{len(cases_)} cases, {bad_total} mismatching values, worst relative error {worst[0]:.3e} "
          f"(case {worst[1]})")
    print("PASS" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
