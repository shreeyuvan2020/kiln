"""Write a model's RoPE cos/sin tables as float32 hex, for the stage testbench.

    python examples/llm-accelerator/gen_rope.py <model.gguf> <vectors-dir> [n_pos]

Writes <dir>/rope_cos.hex and <dir>/rope_sin.hex, one row of n_rot/2 values per position, from the
model's rope dimension and base (hwmath.rope_tables). make_test_vectors does not write them.
"""
import sys
from pathlib import Path

import numpy as np

from kiln import hwmath as hm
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
    hp = model.hparams
    n_pos = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    print(f"n_embd {hp.n_embd}, n_head {hp.n_head}, n_rot {hp.n_rot}, base {hp.rope_base:g}, "
          f"{n_pos} positions")
    if hp.n_embd != 32 or hp.n_rot != 16:
        print(f"warning: rope.v is 2 heads x 16 dims (32 values); these tables are for a "
              f"{hp.n_embd}-wide model, so the stage check will not reproduce")
    out.mkdir(parents=True, exist_ok=True)
    cos, sin = hm.rope_tables(n_pos, hp.n_rot, hp.rope_base)
    write_hex(out / "rope_cos.hex", cos)
    write_hex(out / "rope_sin.hex", sin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
