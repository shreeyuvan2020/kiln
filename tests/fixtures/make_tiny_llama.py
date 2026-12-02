"""Regenerate tests/fixtures/tiny_llama.gguf and the llama.cpp logits the reference is tested against.

The model is random but deterministic: 2 layers, n_embd 64, 4 query heads / 2 KV heads (GQA),
non-default RoPE base, and a mix of F32, Q8_0 and Q4_0 tensors. The tokenizer is copied from
stories260K.gguf because llama.cpp needs a real vocabulary to load a model.

    python tests/fixtures/make_tiny_llama.py <stories260K.gguf>
    <a python with llama-cpp-python> tests/fixtures/make_tiny_llama.py --logits

The second step records llama.cpp's logits (tiny_llama_llamacpp_logits.npy), the independent
expected values for tests/test_reference.py. llama.cpp runs an all-F32 copy of the model (weights
dequantized): on quantized weights it also quantizes activations to 8 bits, which moves the logits
by several percent and would hide real reference bugs behind a loose tolerance.
It also records llama.cpp on the quantized model itself (tiny_llama_llamacpp_q_logits.npy), the
expected values for the hybrid reference (activations="q8_0").
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MODEL = HERE / "tiny_llama.gguf"
LOGITS = HERE / "tiny_llama_llamacpp_logits.npy"
LOGITS_Q = HERE / "tiny_llama_llamacpp_q_logits.npy"
TOKENS = [1, 5, 77, 300, 42, 9, 400, 13]
N_EMBD, N_FF, N_HEAD, N_HEAD_KV, N_LAYER, ROPE_BASE = 64, 96, 4, 2, 2, 5000.0


def build(tokenizer_src: str) -> None:
    import gguf

    src = gguf.GGUFReader(tokenizer_src)
    tok = lambda k: src.fields[k].contents()
    vocab = tok("tokenizer.ggml.tokens")
    rng = np.random.default_rng(1234)
    w = gguf.GGUFWriter(str(MODEL), "llama")
    w.add_name("tiny-llama-fixture")
    w.add_context_length(64)
    w.add_embedding_length(N_EMBD)
    w.add_feed_forward_length(N_FF)
    w.add_block_count(N_LAYER)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_rope_dimension_count(N_EMBD // N_HEAD)
    w.add_rope_freq_base(ROPE_BASE)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)
    w.add_tokenizer_model("llama")
    w.add_token_list(vocab)
    w.add_token_scores(tok("tokenizer.ggml.scores"))
    w.add_token_types(tok("tokenizer.ggml.token_type"))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def add(name, shape, qtype=None, scale=0.15, mean=0.0):
        a = (mean + scale * rng.standard_normal(shape)).astype(np.float32)
        if qtype is None:
            w.add_tensor(name, a)
        else:
            w.add_tensor(name, gguf.quants.quantize(a, qtype), raw_dtype=qtype)

    Q4, Q8 = gguf.GGMLQuantizationType.Q4_0, gguf.GGMLQuantizationType.Q8_0
    kv = N_EMBD // N_HEAD * N_HEAD_KV
    add("token_embd.weight", (len(vocab), N_EMBD), Q4, scale=0.5)
    add("output_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
    add("output.weight", (len(vocab), N_EMBD), Q8)
    for L in range(N_LAYER):
        p = f"blk.{L}."
        add(p + "attn_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
        add(p + "attn_q.weight", (N_EMBD, N_EMBD), Q8, scale=0.3)
        add(p + "attn_k.weight", (kv, N_EMBD), Q8, scale=0.3)
        add(p + "attn_v.weight", (kv, N_EMBD), Q4)
        add(p + "attn_output.weight", (N_EMBD, N_EMBD), Q4)
        add(p + "ffn_norm.weight", (N_EMBD,), mean=1.0, scale=0.1)
        add(p + "ffn_gate.weight", (N_FF, N_EMBD), Q4)
        add(p + "ffn_up.weight", (N_FF, N_EMBD), Q8)
        add(p + "ffn_down.weight", (N_EMBD, N_FF), Q4)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def f32_copy(src: Path, dst: Path) -> None:
    import gguf

    r = gguf.GGUFReader(str(src))
    w = gguf.GGUFWriter(str(dst), r.fields["general.architecture"].contents())
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k in ("general.architecture", "general.file_type"):
            continue
        if f.types[0] == gguf.GGUFValueType.ARRAY:
            w.add_array(k, f.contents())
        else:
            w.add_key_value(k, f.contents(), f.types[0])
    for t in r.tensors:
        a = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        w.add_tensor(t.name, a.reshape([int(d) for d in reversed(t.shape)]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def record_logits() -> None:
    import tempfile

    from llama_cpp import Llama

    f32 = Path(tempfile.mkdtemp()) / "tiny_llama_f32.gguf"
    f32_copy(MODEL, f32)
    llm = Llama(model_path=str(f32), n_ctx=64, logits_all=True, verbose=False, type_k=0, type_v=0)  # F32 KV cache
    llm.eval(TOKENS)
    np.save(LOGITS, np.array(llm.scores[: len(TOKENS)], dtype=np.float32))
    llm = Llama(model_path=str(MODEL), n_ctx=64, logits_all=True, verbose=False, type_k=0, type_v=0)
    llm.eval(TOKENS)
    np.save(LOGITS_Q, np.array(llm.scores[: len(TOKENS)], dtype=np.float32))


if __name__ == "__main__":
    if sys.argv[1:] == ["--logits"]:
        record_logits()
    else:
        build(sys.argv[1])
