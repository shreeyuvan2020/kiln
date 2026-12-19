"""Run tb_shuttle against mini32's position 1 and compare with the reference's L0.out row 1.

    python examples/llm-accelerator/check_shuttle.py [project-dir]

The project needs the RTL in src/ (including wishbone_bridge.v and user_project_wrapper.v), the
testbench in tb/tb_shuttle.v and mini32's vectors in vectors/. The testbench drives the Caravel
wishbone slave the way the management SoC would, so this exercises the pinout and bridge as well as
the layer.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

TOL = 1e-6

NEEDED = ["src/llm_layer.v", "src/matvec_block.v", "src/wishbone_bridge.v", "src/user_project_wrapper.v",
          "tb/tb_shuttle.v", "vectors/embd.hex", "vectors/L0.out.npy", "vectors/L0.k_rope.hex",
          "vectors/L0.v_proj.hex", "vectors/L0.attn_norm.w.hex", "vectors/L0.ffn_norm.w.hex",
          "vectors/rope_cos.hex", "vectors/rope_sin.hex", "vectors/weights/blk.0.attn_q.weight.qs.hex"]


def words(path):
    out = []
    for s in Path(path).read_text().split():
        try:
            out.append(int(s, 16))
        except ValueError:
            out.append(0xFFFFFFFF)
    return np.array(out, dtype=np.uint32)


def main():
    project = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("work/llm-accel")
    missing = [f for f in NEEDED if not (project / f).exists()]
    if missing:
        print(f"{project} is not a project this check can run: missing {len(missing)} of {len(NEEDED)} "
              f"files, first {missing[0]}.")
        return 2
    src, tb = project / "src", project / "tb"
    sim = project / "build" / "sim"
    sim.mkdir(parents=True, exist_ok=True)
    rtl = ["fp_add.v", "fp_mul.v", "fp_div.v", "fp_exp.v", "softmax.v", "attn_score.v", "attn_pv.v",
           "attention_head.v", "silu_mul.v", "rmsnorm.v", "rope.v", "qmv.v", "quantize.v",
           "matvec_block.v", "llm_layer.v", "wishbone_bridge.v", "user_project_wrapper.v"]
    subprocess.run(["iverilog", "-g2012", "-o", str(sim / "shuttle.vvp"), str(tb / "tb_shuttle.v"),
                    *[str(src / f) for f in rtl]], check=True)
    run = subprocess.run(["vvp", "shuttle.vvp"], cwd=sim, capture_output=True, text=True, timeout=3600)
    line = [l for l in run.stdout.splitlines() if "user_project_wrapper wrote" in l]
    print(line[-1] if line else run.stdout[-400:])
    if not line or "PASS" not in line[-1]:
        return 1
    got = words(sim / "L0.out_shuttle.hex")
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
