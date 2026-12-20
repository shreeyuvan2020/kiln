import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from kiln import tools
from kiln.gguf_model import GGUFModel
from kiln.reference import Reference

FIX = Path(__file__).parent / "fixtures"
TOKENS = [1, 5, 77, 300, 42, 9, 400, 13]  # same as fixtures/make_tiny_llama.py


@pytest.fixture
def model_ws(env):
    (env / "models").mkdir()
    shutil.copy(FIX / "tiny_llama.gguf", env / "models" / "tiny.gguf")
    return "models/tiny.gguf"


def test_reference_logits_match_llama_cpp():
    """Independent check against llama.cpp on a GQA model with F32, Q8_0 and Q4_0 tensors.

    The expected logits come from llama.cpp running the same weights dequantized to F32 (see the
    fixture script), so only llama.cpp's F16 KV cache separates the two.
    """
    expected = np.load(FIX / "tiny_llama_llamacpp_logits.npy")
    got = Reference(GGUFModel(FIX / "tiny_llama.gguf")).forward(TOKENS, layers=set())["logits"]
    rel = np.linalg.norm(got - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert rel.max() < 1e-5, rel
    assert (got.argmax(1) == expected.argmax(1)).all()


def test_hybrid_reference_matches_llama_cpp_quantized_path():
    """llama.cpp on the quantized model quantizes activations to Q8_0 too; only float summation order differs."""
    expected = np.load(FIX / "tiny_llama_llamacpp_q_logits.npy")
    m = GGUFModel(FIX / "tiny_llama.gguf")
    rel = lambda got: (np.linalg.norm(got - expected, axis=1) / np.linalg.norm(expected, axis=1)).max()
    assert rel(Reference(m, "q8_0").forward(TOKENS, layers=set())["logits"]) < 1e-5
    assert rel(Reference(m, "f32").forward(TOKENS, layers=set())["logits"]) > 1e-2  # the modes really differ


def test_matvec_exact_is_correctly_rounded():
    """Exact rational sum vs the float32 result: no neighbouring float32 may be closer."""
    from fractions import Fraction

    from kiln import quant

    rng = np.random.default_rng(0)
    f16 = lambda b: Fraction(float(np.array(b, np.uint16).view(np.float16)))
    for _ in range(10):
        nb = int(rng.integers(1, 6))
        w = rng.integers(-128, 128, (4, nb, 32)).astype(np.int8)
        a = rng.integers(-127, 128, (3, nb, 32)).astype(np.int8)
        wd = (rng.integers(0, 0x7C00, (4, nb)) | rng.integers(0, 2, (4, nb)) << 15).astype(np.uint16)
        ad = rng.integers(0, 0x7C00, (3, nb)).astype(np.uint16)
        y = quant.matvec_exact(w, wd, a, ad)
        for t in range(3):
            for r in range(4):
                exact = sum(Fraction(int(w[r, b].astype(np.int64) @ a[t, b])) * f16(wd[r, b]) * f16(ad[t, b]) for b in range(nb))
                v = y[t, r]
                err = abs(Fraction(float(v)) - exact)
                for n in (np.nextafter(v, np.float32(np.inf)), np.nextafter(v, np.float32(-np.inf))):
                    assert abs(Fraction(float(n)) - exact) >= err


def test_quantize_q8_0_follows_llama_cpp():
    from kiln import quant

    x = np.array([[0.5, -1.0, 0.25, 2.54] + [0.0] * 28, [0.0] * 32], dtype=np.float32)
    q, d = quant.quantize_q8_0(x)
    assert d[1, 0] == 0 and not q[1].any()                                  # all-zero block
    assert np.float16(np.uint16(d[0, 0]).view(np.float16)) == np.float16(2.54 / 127)
    assert list(q[0, 0, :4]) == [25, -50, 12, 127]                          # 12.5 -> 12: ties to even


def test_quantize_q8_0_pads_rows_to_whole_blocks():
    """stories260K's n_ff = 172 is not a multiple of 32: a row takes ceil(K / 32) blocks, the last one zero-padded.

    The scales are llama.cpp's quantize_row_q8_0_ref on the same rows zero-padded to 192.
    """
    from kiln import quant

    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 172)).astype(np.float32) * 3
    x[1, 100:] = 0.0                                                # a row whose last blocks are all padding
    q, d = quant.quantize_q8_0(x)
    assert q.shape == (3, 6, 32) and d.shape == (3, 6)
    assert d.tolist() == [[11289, 10797, 10958, 11188, 10871, 10743],
                          [11351, 10779, 10619, 9608, 0, 0],
                          [10860, 10754, 10981, 10865, 11192, 10511]]
    assert not q[0, 5, 12:].any() and not q[1, 4:].any()             # the padding quantizes to zero
    q160, d160 = quant.quantize_q8_0(x[:, :160])                    # whole blocks do not see the padding
    assert np.array_equal(d[:, :5], d160) and np.array_equal(q[:, :5], q160)

def test_gguf_inspect_reports_shapes_and_bandwidth(model_ws):
    r = tools.gguf_inspect(model_ws, board="kv260")
    hp = r["hparams"]
    assert (hp["n_layer"], hp["n_embd"], hp["n_head"], hp["n_head_kv"], hp["head_dim"], hp["rope_base"]) == (2, 64, 4, 2, 16, 5000.0)
    assert r["quant_types"]["Q4_0"]["bits_per_weight"] == 4.5 and r["quant_types"]["Q8_0"]["tensors"] == 7
    emb = 512 * 64 // 32 * 18  # Q4_0: 18 bytes per 32 weights
    assert r["bytes_read_per_token"] == r["weight_bytes"] - emb + emb // 512
    assert r["board"]["weights_fit_on_chip"] and "tokens_per_s_ceiling_peak_bw" not in r["board"]
    assert tools.gguf_inspect(model_ws, board="nope")["ok"] is False
    # any other board: describe its memory instead of naming it
    tiny = tools.gguf_inspect(model_ws, ddr_gbps=1.0, ddr_gb=1, onchip_mb=0.001)["board"]
    assert tiny["board"] == "custom" and not tiny["weights_fit_on_chip"] and tiny["fits_in_ddr"]
    assert tiny["tokens_per_s_ceiling_peak_bw"] == round(1e9 / r["bytes_read_per_token"], 1)
    assert tools.gguf_inspect(model_ws, ddr_gbps=-1, ddr_gb=1)["ok"] is False
    assert tools.gguf_inspect("../outside.gguf")["ok"] is False


def test_gguf_inspect_rejects_non_gguf(env):
    (env / "bad.gguf").write_bytes(b"not a model")
    assert tools.gguf_inspect("bad.gguf")["ok"] is False


def _vectors(model_ws, **kw):
    tools.project_init("hw")
    r = tools.make_test_vectors("hw", model_ws, tokens=TOKENS[:4], **kw)
    assert r["ok"], r
    return r


def _dump(env, stage: str, a: np.ndarray) -> None:
    d = env / "hw" / "build" / "sim" / "dump"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{stage}.hex").write_text("".join(f"{int(u):08x}\n" for u in a.astype("<f4").reshape(-1).view("<u4")))


def test_make_test_vectors_files_and_generation(env, model_ws):
    r = _vectors(model_ws, n_generate=2, layers=[1])
    vec = env / "hw" / "vectors"
    mf = json.loads((vec / "manifest.json").read_text())
    names = [s["name"] for s in mf["stages"]]
    assert names[0] == "embd" and names[-1] == "logits" and "L1.q_rope" in names and not any(n.startswith("L0.") for n in names)
    assert len(r["tokens"]) == 6 and mf["tokens"] == r["tokens"]
    logits = np.load(vec / "logits.npy")
    assert r["tokens"][4] == int(logits[3].argmax()) and r["tokens"][5] == int(logits[4].argmax())  # greedy
    hexwords = (vec / "L1.k_rope.hex").read_text().split()
    k = np.load(vec / "L1.k_rope.npy")
    assert k.shape == (6, 32) and len(hexwords) == k.size
    assert np.array([int(h, 16) for h in hexwords], dtype=np.uint32).view(np.float32)[33] == k[1, 1]


def test_compare_passes_on_exact_dumps_and_partial_positions(env, model_ws):
    _vectors(model_ws, n_generate=0)
    vec = env / "hw" / "vectors"
    _dump(env, "embd", np.load(vec / "embd.npy"))
    _dump(env, "L0.attn_norm", np.load(vec / "L0.attn_norm.npy")[:2])  # hardware ran 2 of 4 positions
    r = tools.compare_vectors("hw")
    assert r["ok"] and r["stages_compared"] == 2 and r["stages_missing"] > 0
    assert r["results"][1]["rel_err"] == 0.0


def test_compare_finds_first_diverging_stage_and_locates_the_element(env, model_ws):
    _vectors(model_ws, n_generate=0)
    vec = env / "hw" / "vectors"
    for name in ("L0.q_proj", "L0.q_rope", "L0.attn", "L0.attn_out"):
        a = np.load(vec / f"{name}.npy")
        if name != "L0.q_proj":
            a = a.copy()
            a[2, 1 * 16 + 5] += 3.0  # position 2, head 1, dim 5 is wrong from q_rope onward
        _dump(env, name, a)
    r = tools.compare_vectors("hw")
    assert r["ok"] is False and r["stages_passed"] == 1
    f = r["first_failure"]
    assert f["stage"] == "L0.q_rope"
    assert f["worst"][0] == {**f["worst"][0], "position": 2, "index": 21, "head": 1, "dim": 5}
    assert "head" not in next(x for x in r["results"] if x["stage"] == "L0.attn_out").get("worst", [{}])[0]
    assert tools.compare_vectors("hw", rel_tol=10.0)["ok"]


def test_compare_reports_x_values_and_bad_lengths(env, model_ws):
    _vectors(model_ws, n_generate=0)
    d = env / "hw" / "build" / "sim" / "dump"
    d.mkdir(parents=True)
    emb = np.load(env / "hw" / "vectors" / "embd.npy").astype("<f4").reshape(-1).view("<u4")
    lines = [f"{int(u):08x}" for u in emb]
    lines[7] = "xxxxxxxx"
    (d / "embd.hex").write_text("\n".join(lines) + "\n")
    (d / "L0.attn_norm.hex").write_text("3f800000\n" * 5)
    r = tools.compare_vectors("hw")
    assert r["first_failure"]["stage"] == "embd" and r["first_failure"]["x_or_nan_values"] == 1
    assert r["first_failure"]["worst"][0]["index"] == 7
    assert "expected" in next(x for x in r["results"] if x["stage"] == "L0.attn_norm")["problem"]


def test_compare_needs_vectors_and_dumps(env, model_ws):
    tools.project_init("hw")
    assert "make_test_vectors" in tools.compare_vectors("hw")["error"]
    tools.make_test_vectors("hw", model_ws, tokens=[1], n_generate=0)
    assert tools.compare_vectors("hw")["ok"] is False
    assert tools.make_test_vectors("hw", model_ws, tokens=[99999])["ok"] is False
    assert tools.make_test_vectors("hw", model_ws, layers=[7])["ok"] is False


def test_gguf_inspect_sizes_a_model_for_a_chip(model_ws):
    r = tools.gguf_inspect(model_ws, chip="sky130A", die_mm2=0.5)
    assert r["weight_bytes"] == 101376 and r["parameters"] == 127296 and r["bytes_read_per_token"] == 82980   # the fixture's own numbers
    c = r["chip"]
    # by hand: SRAM = 0.5 mm2 * 0.6 * 7.2 KB/mm2 * 1024 = 2211 B; logic 0.2 mm2 / 21,600 um2 = 9 MACs at 85 MHz
    assert c["sram_bytes"] == 2211 and not c["weights_fit_on_chip"] and c["mac_units"] == 9
    assert c["tokens_per_s_compute_ceiling"] == round(9 * 85e6 / 127296, 2)                            # 6009.62
    assert c["bytes_streamed_per_token"] == 80768 and c["tokens_per_s_memory_ceiling"] == round(0.2e9 / 80768.16, 2)
    assert c["tokens_per_s_ceiling"] == c["tokens_per_s_memory_ceiling"] < c["tokens_per_s_compute_ceiling"]
    assert c["die_mm2_for_weights_in_sram"] == round(101376 / (7.2 * 1024) / 0.6, 2)                   # 22.92
    # a die big enough for the weights is compute-limited and streams nothing
    big = tools.gguf_inspect(model_ws, chip="sky130A", die_mm2=40)["chip"]
    assert big["weights_fit_on_chip"] and big["tokens_per_s_memory_ceiling"] is None and "compute" in big["assessment"]
    assert big["tokens_per_s_ceiling"] == big["tokens_per_s_compute_ceiling"]
    # a slot defaults to its core; gf180 SRAM is less dense than sky130's
    slot = tools.gguf_inspect(model_ws, chip="wafer.space/1x1", ddr_gbps=1)["chip"]
    assert slot["die_mm2"] == 12.93 and slot["pdk"] == "gf180mcuD" and slot["external_gbps"] == 1
    assert slot["sram_bytes"] < tools.gguf_inspect(model_ws, chip="sky130A", die_mm2=12.93)["chip"]["sram_bytes"]
    for bad in ({"chip": "sky130A"}, {"chip": "intel18", "die_mm2": 5}, {"chip": "sky130A", "die_mm2": 5, "sram_fraction": 1.0}):
        assert tools.gguf_inspect(model_ws, **bad)["ok"] is False


def test_make_model_vectors_writes_the_flat_layout(env, model_ws):
    from kiln import quant

    tools.project_init("hw")
    r = tools.make_model_vectors("hw", model_ws, tokens=TOKENS[:2])
    assert r["ok"], r
    flat = env / "hw" / "vectors" / "flat"
    m = GGUFModel(env / model_ws)
    hp = m.hparams
    nb = hp.n_embd // 32
    # [layer][row][block]: Q is n_layer x n_embd rows, each with n_embd/32 blocks
    qs = (flat / "Q.qs.hex").read_text().split()
    qd = (flat / "Q.d.hex").read_text().split()
    assert len(qs) == hp.n_layer * hp.n_embd * nb and len(qd) == len(qs)
    assert len((flat / "D.qs.hex").read_text().split()) == hp.n_layer * hp.n_ff * nb   # ffn is n_ff wide
    assert all(len(w) == 64 for w in qs[:4]) and all(len(w) == 4 for w in (flat / "Q.d.hex").read_text().split()[:4])
    # byte 0 least significant: decode layer 0, row 0, block 0 back to the int8 the quantizer produced
    want_q, want_d = quant.quantize_q8_0(m.weight("blk.0.attn_q.weight"))
    got = np.frombuffer(bytes.fromhex(qs[0]), dtype=np.uint8).view(np.int8)[::-1]   # _words reverses each row
    assert (got == want_q[0, 0]).all()
    assert int((flat / "Q.d.hex").read_text().split()[0], 16) == int(want_d[0, 0])
    # emb and out are one matrix each: n_vocab rows
    assert len((flat / "emb.qs.hex").read_text().split()) == hp.n_vocab * nb
    assert len((flat / "norm_attn.hex").read_text().split()) == hp.n_layer * hp.n_embd
    assert len((flat / "norm_out.hex").read_text().split()) == hp.n_embd
    assert len((flat / "rope_cos.hex").read_text().split()) == 2 * (hp.n_rot // 2)
    ascale = np.array([int((flat / "ascale.hex").read_text().strip(), 16)], dtype=np.uint32).view(np.float32)[0]
    assert ascale == np.float32(1 / np.sqrt(hp.head_dim))
    assert [int(w, 16) for w in (flat / "tokens.hex").read_text().split()] == TOKENS[:2]
    assert tools.make_model_vectors("hw", model_ws, tokens=[10 ** 6])["ok"] is False


def test_compare_vectors_splits_a_combined_model_dump(env, model_ws):
    tools.project_init("hw")
    tools.make_test_vectors("hw", model_ws, tokens=TOKENS[:3], n_generate=0)
    vec = env / "hw" / "vectors"
    kinds = {"embd": 0, "q_proj": 1, "k_proj": 2, "v_proj": 3, "q_rope": 4, "k_rope": 5, "attn": 6,
             "resid_attn": 7, "out": 8}
    mf = json.loads((vec / "manifest.json").read_text())
    lines = []
    for st in mf["stages"]:
        name = st["name"]
        if name in ("out_norm", "logits"):
            kind, layer = (9 if name == "out_norm" else 10), 0
        elif name.startswith("L"):
            layer, base = int(name[1:].split(".")[0]), name.split(".", 1)[1]
            if base not in kinds:
                continue
            kind = kinds[base]
        else:
            kind, layer = 0, 0
        a = np.load(vec / f"{name}.npy").astype("<f4").reshape(-1).view("<u4")
        per_pos = a.size // st["shape"][0]
        for i, u in enumerate(a):
            lines.append(f"{kind} {layer} {i // per_pos} {i % per_pos} {int(u):08x}")
    dump = env / "hw" / "build" / "sim" / "model_dump.txt"
    dump.parent.mkdir(parents=True)
    dump.write_text("\n".join(reversed(lines)) + "\n")          # any order: the splitter sorts by pos, addr

    r = tools.compare_vectors("hw", split_dump="build/sim/model_dump.txt")
    assert r["ok"], r
    assert r["split"]["L0.q_proj"] == 3 * 64 and r["split"]["embd"] == 3 * 64
    assert r["stages_missing"] >= 1          # attn_out has no dump kind, so it stays missing

    # one wrong value in layer 1's attention lands on L1.attn, not on an earlier stage
    bad = [ln for ln in lines if not ln.startswith("6 1 ")]
    bad.append("6 1 1 0 3f800000")
    dump.write_text("\n".join(bad) + "\n")
    r = tools.compare_vectors("hw", split_dump="build/sim/model_dump.txt")
    assert r["ok"] is False and r["first_failure"]["stage"] == "L1.attn"

    dump.write_text("0 0 0 0 zzzz\n")
    assert "hex digits" in tools.compare_vectors("hw", split_dump="build/sim/model_dump.txt")["error"]
    assert "No combined dump" in tools.compare_vectors("hw", split_dump="nope.txt")["error"]
