"""Check attention_head.v against hwmath.attention for one head and one query position.

    python examples/llm-accelerator/check_attention_head.py [src-dir]

The head drives attn_score, softmax and attn_pv, all verified bit-exact, so the result should be exact.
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
    rng = np.random.default_rng(61)
    f32 = lambda a: np.asarray(a, np.float32)
    out = []
    for t in range(1, 9):
        for _ in range(3):
            q = f32(rng.standard_normal(16) * 2.0)
            k = f32(rng.standard_normal((t, 16)) * 2.0)
            v = f32(rng.standard_normal((t, 16)))
            out.append((q, k, v, np.float32(0.25)))
        # a query that matches one key exactly, and a negative-value row
        q = f32(rng.standard_normal(16))
        k = f32(rng.standard_normal((t, 16)))
        k[t - 1] = q
        out.append((q, k, f32(-np.abs(rng.standard_normal((t, 16)))), np.float32(0.25)))
    return out


def want(q, k, v, scale):
    t = k.shape[0]
    qf = np.zeros((t, 16), np.float32)
    qf[t - 1] = q                      # causal: only the last query sees every key
    o = hm.attention(qf, k, v, 1, 1, 16, np.float32(scale))
    return o[t - 1]


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "fp_div.v", "fp_exp.v", "softmax.v",
                             "attn_score.v", "attn_pv.v", "attention_head.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"),
                    str(HERE / "tb" / "tb_attention_head.v"), *map(str, rtl)], check=True)

    bad_total = 0
    worst = (0.0, None)
    cs = cases()
    for n, (q, k, v, sc) in enumerate(cs):
        for name, arr in (("q.hex", q), ("k.hex", k.ravel()), ("v.hex", v.ravel()), ("s.hex", np.atleast_1d(sc))):
            with open(tmp / name, "w") as f:
                for x in arr:
                    f.write("%08x\n" % int(np.float32(x).view(np.uint32)))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+q={tmp}/q.hex", f"+k={tmp}/k.hex", f"+v={tmp}/v.hex",
                        f"+s={tmp}/s.hex", f"+n={k.shape[0]}", f"+o={tmp}/o.hex"],
                       check=True, capture_output=True)
        got = words(tmp / "o.hex")
        exp = np.atleast_1d(want(q, k, v, sc).view(np.uint32))
        if len(got) != 16:
            print(f"case {n}: got {len(got)} outputs, expected 16")
            return 1
        bad = np.nonzero(got != exp)[0]
        bad_total += len(bad)
        rel = np.abs(got.view(np.float32) - exp.view(np.float32)) / np.maximum(np.abs(exp.view(np.float32)), 1e-30)
        rel = np.where(np.isnan(rel), np.inf, rel)
        if float(rel.max()) > worst[0]:
            worst = (float(rel.max()), n)
        if len(bad):
            print(f"case {n} (T={k.shape[0]}): {len(bad)} mismatches, first at dim {bad[0]}: "
                  f"got {got[bad[0]]:08x}, want {exp[bad[0]]:08x}")
    print(f"{len(cs)} cases, {bad_total} mismatching values, worst relative error {worst[0]:.3e} (case {worst[1]})")
    print("PASS" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
