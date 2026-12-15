"""Build a small llama GGUF (Q8_0 weights, F32 norms) to run the accelerator's stage check against.

n_embd 32, n_ff 32, 2 heads of 16, 1 layer, 512 tokens: every weight row is one Q8_0 block, so a full
q_proj matrix is 32 rows x 34 bytes. The weights are random (fixed seed) and the vocabulary is
synthetic, so nothing is downloaded: the point of the model is to give `make_test_vectors` a real
llama-architecture graph with Q8_0 blocks, not to produce sensible text.

    python examples/llm-accelerator/make_mini32.py work/mini32.gguf

The output has to land inside KILN_WORKSPACE, because that is all kiln reads.
"""
import argparse
from pathlib import Path

import gguf
import numpy as np

N_EMBD, N_FF, N_HEAD, N_HEAD_KV, N_LAYER, N_VOCAB = 32, 32, 2, 2, 1, 512
ROPE_BASE = 10000.0


def vocabulary(n: int) -> tuple[list[str], list[float], list[int]]:
    """A llama-shaped vocabulary: <unk>, <s>, </s> then placeholders. The strings only label tokens."""
    tokens = ["<unk>", "<s>", "</s>"] + [f"<{i}>" for i in range(3, n)]
    scores = [0.0] * n
    types = [2, 3, 3] + [1] * (n - 3)          # UNKNOWN, CONTROL, CONTROL, then NORMAL
    return tokens, scores, types


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", nargs="?", default="mini32.gguf", help="output .gguf (must be inside KILN_WORKSPACE)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tokens, scores, types = vocabulary(N_VOCAB)

    w = gguf.GGUFWriter(str(out), "llama")
    w.add_name("mini32")
    w.add_context_length(64)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_block_count(N_LAYER)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    Q8 = gguf.GGMLQuantizationType.Q8_0

    def add(name, shape, qtype=None, scale=0.15, mean=0.0):
        a = (mean + scale * rng.standard_normal(shape)).astype(np.float32)
        w.add_tensor(name, a if qtype is None else gguf.quants.quantize(a, qtype), raw_dtype=qtype)

    kv = N_EMBD // N_HEAD * N_HEAD_KV
    add("token_embd.weight", (N_VOCAB, N_EMBD), Q8, scale=0.5)
    add("output_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
    add("output.weight", (N_VOCAB, N_EMBD), Q8)
    for L in range(N_LAYER):
        p = f"blk.{L}."
        add(p + "attn_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
        add(p + "attn_q.weight", (N_EMBD, N_EMBD), Q8, scale=0.3)
        add(p + "attn_k.weight", (kv, N_EMBD), Q8, scale=0.3)
        add(p + "attn_v.weight", (kv, N_EMBD), Q8)
        add(p + "attn_output.weight", (N_EMBD, N_EMBD), Q8)
        add(p + "ffn_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
        add(p + "ffn_gate.weight", (N_FF, N_EMBD), Q8)
        add(p + "ffn_up.weight", (N_FF, N_EMBD), Q8)
        add(p + "ffn_down.weight", (N_EMBD, N_FF), Q8)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({out.stat().st_size} bytes, {N_VOCAB} tokens, seed {args.seed})")


if __name__ == "__main__":
    main()
