"""Check quantize.v against kiln.quant.quantize_q8_0: generate rows, run Icarus, compare.

    python examples/llm-accelerator/check_quantize.py [src-dir]

The quantiser repeats the reference's float32 operations, so the scale and every int8 should match
exactly.
Needs iverilog on PATH (LibreLane's nix shell provides it) and kiln importable.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kiln import quant

HERE = Path(__file__).parent


def rows():
    rng = np.random.default_rng(71)
    f32 = lambda a: np.asarray(a, np.float32)
    # 1e-4 and 5e-4 put the scale below the fp16 minimum normal, where the subnormal path lives
    out = [f32(rng.standard_normal(32)) * s for s in (1e-4, 5e-4, 1e-3, 1.0, 7.0, 1e3)]
    out += [f32(rng.uniform(-1, 1, 32)) for _ in range(6)]
    # the shape a norm output has: mostly around one, a few large values
    v = f32(rng.standard_normal(32) * 0.5)
    v[3] = 40.0
    v[17] = -25.0
    out.append(v)
    out.append(f32(np.zeros(32)))                 # amax 0: scale 0, all q 0
    out.append(f32(np.ones(32)))                  # every value at the top of the range
    out.append(f32(np.arange(-16, 16, dtype=np.float32)))
    return out


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "src"
    rtl = [src / f for f in ("fp_add.v", "fp_mul.v", "fp_div.v", "quantize.v")]
    tmp = Path(tempfile.mkdtemp())
    subprocess.run(["iverilog", "-g2012", "-o", str(tmp / "tb.vvp"), str(HERE / "tb" / "tb_quantize.v"),
                    *map(str, rtl)], check=True)

    bad = 0
    rs = rows()
    for n, x in enumerate(rs):
        with open(tmp / "x.hex", "w") as f:
            for v in x:
                f.write("%08x\n" % int(np.float32(v).view(np.uint32)))
        subprocess.run(["vvp", str(tmp / "tb.vvp"), f"+x={tmp}/x.hex", f"+o={tmp}/o.hex"],
                       check=True, capture_output=True)
        lines = (tmp / "o.hex").read_text().split()
        got_d = int(lines[0], 16)
        got_q = np.array([int(w, 16) for w in lines[1:5]], dtype=np.uint64).view(np.int8)
        q, d = quant.quantize_q8_0(np.asarray(x, np.float32)[None])
        want_d = int(d[0, 0])
        want_q = q[0, 0].astype(np.int8)
        if got_d != want_d or not np.array_equal(got_q, want_q):
            bad += 1
            print(f"row {n}: d got {got_d:04x} want {want_d:04x}; "
                  f"{int((got_q != want_q).sum())} of 32 q differ")
            if bad == 1:
                print("  got q:", got_q[:8], " want q:", want_q[:8])
    print(f"{len(rs)} rows, {bad} mismatching rows")
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
