"""Run tb_llm_layer against mini32's position 1 and compare with the reference's L0.out row 1.

    python examples/llm-accelerator/check_llm_layer.py [project-dir]

Runs iverilog/vvp inside <project>/build/sim so the testbench's ../../vectors paths resolve, then
compares the layer's output with vectors/L0.out.npy row 1. Every unit repeats the reference's float32
operations, so the layer should match exactly; the tolerance is 1e-6 for the report's sake.
Needs iverilog on PATH (LibreLane's nix shell provides it).
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TOL = 1e-6


def words(path):
    """Hex words from a dump; x/z become a sentinel so a failing run still counts."""
    out = []
    for s in Path(path).read_text().split():
        try:
            out.append(int(s, 16))
        except ValueError:
            out.append(0xFFFFFFFF)
    return np.array(out, dtype=np.uint32)


NEEDED = ["src/llm_layer.v", "tb/tb_llm_layer.v", "vectors/embd.hex", "vectors/L0.out.npy",
          "vectors/L0.k_rope.hex", "vectors/L0.v_proj.hex", "vectors/L0.attn_norm.w.hex",
          "vectors/L0.ffn_norm.w.hex", "vectors/rope_cos.hex", "vectors/rope_sin.hex",
          "vectors/weights/blk.0.attn_q.weight.qs.hex"]


def main():
    project = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/llm-accel")
    missing = [f for f in NEEDED if not (project / f).exists()]
    if missing:
        print(f"{project} is not a project this check can run: missing {len(missing)} of {len(NEEDED)} "
              f"files, first {missing[0]}.")
        print("This is the only checker that needs a project: it runs a whole layer against mini32's")
        print("vectors. Build one with the README's reproduction steps (make_mini32, project_init,")
        print("make_test_vectors, gen_norm, gen_rope), or pass the path to one:")
        print("  python examples/llm-accelerator/check_llm_layer.py work/llm-accel")
        return 2
    src, tb = project / "src", project / "tb"
    sim = project / "build" / "sim"
    sim.mkdir(parents=True, exist_ok=True)
    rtl = ["fp_add.v", "fp_mul.v", "fp_div.v", "fp_exp.v", "softmax.v", "attn_score.v", "attn_pv.v",
           "attention_head.v", "silu_mul.v", "rmsnorm.v", "rope.v", "qmv.v", "quantize.v",
           "matvec_block.v", "llm_layer.v"]
    subprocess.run(["iverilog", "-g2012", "-o", str(sim / "layer.vvp"), str(tb / "tb_llm_layer.v"),
                    *[str(src / f) for f in rtl]], check=True)
    run = subprocess.run(["vvp", "layer.vvp"], cwd=sim, capture_output=True, text=True, timeout=3600)
    line = [l for l in run.stdout.splitlines() if "llm_layer wrote" in l]
    print(line[-1] if line else run.stdout[-400:])
    if not line or "PASS" not in line[-1]:
        return 1
    got = words(sim / "L0.out_layer.hex")
    want = np.load(project / "vectors" / "L0.out.npy")[1].astype(np.float32)
    if len(got) != 32:
        print(f"got {len(got)} outputs, expected 32")
        return 1
    err = np.abs(got.view(np.float32) - want)
    rel = np.where(np.isnan(err / np.maximum(np.abs(want), 1e-30)), np.inf,
                   err / np.maximum(np.abs(want), 1e-30))
    print(f"L0.out position 1: max absolute error {float(err.max()):.3e}, "
          f"worst relative {float(rel.max()):.3e}")
    ok = float(rel.max()) <= TOL
    print("PASS" if ok else f"FAIL: worst {float(rel.max()):.3e} > {TOL:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
