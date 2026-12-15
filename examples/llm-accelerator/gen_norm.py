"""Write a model's RMSNorm weights (and its epsilon) as float32 hex, for the stage testbench.

    python examples/llm-accelerator/gen_norm.py <model.gguf> <vectors-dir> [layer ...]

make_test_vectors writes every matmul's weights but not the norm weights, which are not part of a
quantised matmul. Writes <dir>/L<L>.attn_norm.w.hex, <dir>/L<L>.ffn_norm.w.hex and <dir>/rms_eps.hex.
"""
import sys
from pathlib import Path

import numpy as np

from kiln.gguf_model import GGUFModel


def write_hex(path: Path, values: np.ndarray) -> None:
    with open(path, "w") as f:
        for v in np.asarray(values, np.float32).ravel():
            f.write("%08x\n" % int(np.float32(v).view(np.uint32)))


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    model, out = GGUFModel(Path(sys.argv[1])), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(a) for a in sys.argv[3:]] or list(range(model.hparams.n_layer))
    for layer in layers:
        for kind in ("attn_norm", "ffn_norm"):
            name = f"blk.{layer}.{kind}.weight"
            write_hex(out / f"L{layer}.{kind}.w.hex", model.weight(name))
            print(f"{name}: {model.weight(name).shape}")
    write_hex(out / "rms_eps.hex", np.float32(model.hparams.eps))
    print(f"eps {model.hparams.eps:g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
