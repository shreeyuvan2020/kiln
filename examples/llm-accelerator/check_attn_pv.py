"""Check attn_pv.v against hwmath.dot8 applied to each value column, as hwmath.attention does.

    python examples/llm-accelerator/check_attn_pv.py [src-dir]

Every key is its own lane for T <= 8 and the tree follows the reference, so results should be exact.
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
    rng = np.random.default_rng(41)
    f32 = lambda a: np.asarray(a, np.float32)
    out = []
    for t in range(1, 9):
        # softmax-like probabilities, and values like a projection output
        for _ in range(4):
            s = f32(rng.standard_normal(t) * 3.0)
            p = hm.div(hm.exp(hm.sub(s, s.max())), hm.dot8(hm.exp(hm.sub(s, s.max())), np.ones(t, np.float32)))
            out.append((p, f32(rng.standard_normal((t, 16)) * 10.0 ** rng.integers(-4, 5))))
        # one-hot and uniform probabilities, and a negative value row
        p = np.zeros(t, np.float32); p[0] = 1.0
        out.append((p, f32(rng.standard_normal((t, 16)))))
        out.append((f32(np.full(t, 1.0 / t)), f32(-np.abs(rng.standard_normal((t, 16))))))
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "attn_pv.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_attn_pv.v"),
                    *map(str, rtl)], check=True)

    bad_total = 0
    worst = (0.0, None)
    cs = cases()
    for n, (p, v) in enumerate(cs):
        with open(tmp / "p.hex", "w") as f:
            for x in p:
                f.write("%08x\n" % int(np.float32(x).view(np.uint32)))
        with open(tmp / "v.hex", "w") as f:
            for d in range(16):
                for j in range(len(p)):
                    f.write("%08x\n" % int(np.float32(v[j, d]).view(np.uint32)))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+p={tmp}/p.hex", f"+v={tmp}/v.hex",
                        f"+n={len(p)}", f"+o={tmp}/o.hex"], check=True, capture_output=True)
        got = words(tmp / "o.hex")
        want = np.stack([hm.dot8(p, v[:, d]) for d in range(16)]).astype(np.float32).view(np.uint32)
        if len(got) != 16:
            print(f"case {n}: got {len(got)} outputs, expected 16")
            return 1
        bad = np.nonzero(got != want)[0]
        bad_total += len(bad)
        rel = np.abs(got.view(np.float32) - want.view(np.float32)) / np.maximum(np.abs(want.view(np.float32)), 1e-30)
        rel = np.where(np.isnan(rel), np.inf, rel)
        if float(rel.max()) > worst[0]:
            worst = (float(rel.max()), n)
        if len(bad):
            print(f"case {n} (T={len(p)}): {len(bad)} mismatches, first at dim {bad[0]}: "
                  f"got {got[bad[0]]:08x}, want {want[bad[0]]:08x}")
    print(f"{len(cs)} cases, {bad_total} mismatching values, worst relative error {worst[0]:.3e} (case {worst[1]})")
    print("PASS" if bad_total == 0 else "FAIL")
    return 0 if bad_total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
