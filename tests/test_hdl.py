"""hdl/qmatvec.v must be bit-exact with quant.matvec_exact. Needs Icarus Verilog (iverilog, vvp)."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vivado_llm import quant, tools

HDL = Path(__file__).parents[1] / "hdl"
FIX = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")


def _compile(tmp: Path, bits: int) -> Path:
    exe = tmp / f"tb{bits}.vvp"
    if not exe.exists():
        subprocess.run(["iverilog", "-g2005", f"-Ptb_qmatvec.W_BITS={bits}", "-o", str(exe),
                        str(HDL / "qmatvec.v"), str(HDL / "tb_qmatvec.v")], check=True)
    return exe


def _run(tmp: Path, bits: int, rows: int, nb: int, T: int, w: Path, a: Path, out: Path) -> None:
    r = subprocess.run(["vvp", "-n", str(_compile(tmp, bits)), f"+ROWS={rows}", f"+NB={nb}", f"+T={T}",
                        f"+WD={w}.d.hex", f"+WQS={w}.qs.hex", f"+AD={a}.d.hex", f"+AQS={a}.qs.hex", f"+OUT={out}"],
                       capture_output=True, text=True, timeout=300)
    assert "DONE" in r.stdout, r.stdout


def test_every_fixture_matmul_is_bit_exact(env, tmp_path):
    """Q4_0 and Q8_0 matmuls of a real (tiny) model, including GQA k/v and the output head."""
    (env / "models").mkdir()
    shutil.copy(FIX / "tiny_llama.gguf", env / "models" / "t.gguf")
    tools.project_init("hw")
    assert tools.make_test_vectors("hw", "models/t.gguf", tokens=[1, 5, 77, 300], n_generate=0, activations="q8_0")["ok"]
    vec, dump = env / "hw" / "vectors", env / "hw" / "build" / "sim" / "dump"
    dump.mkdir(parents=True)
    matmuls = json.loads((vec / "manifest.json").read_text())["matmuls"]
    assert {m["type"] for m in matmuls} == {"Q4_0", "Q8_0"} and matmuls[-1]["stage"] == "logits"
    for m in matmuls:
        _run(tmp_path, 4 if m["type"] == "Q4_0" else 8, m["rows"], m["blocks"], m["positions"],
             vec / m["weight"], vec / m["input"], dump / f"{m['stage']}.hex")
    r = tools.compare_vectors("hw", rel_tol=0.0)
    assert r["ok"] and r["stages_compared"] == len(matmuls), r.get("first_failure")


def _edge_cases(bits: int):
    """Weights (R, 4, 32), activations (T, 4, 32) and fp16 scales whose products hit rounding ties,
    a carry into the next binade, signs, zero, fp16 subnormals and the largest exponents."""
    rng = np.random.default_rng(7)
    hi = 7 if bits == 4 else 127
    R, T, nb = 6, 10, 4
    w = rng.integers(-8 if bits == 4 else -128, hi + 1, (R, nb, 32)).astype(np.int8)
    wd = rng.integers(0, 0x7C00, (R, nb)).astype(np.uint16) | (rng.integers(0, 2, (R, nb)) << 15).astype(np.uint16)
    a = rng.integers(-127, 128, (T, nb, 32)).astype(np.int8)
    ad = rng.integers(0, 0x7C00, (T, nb)).astype(np.uint16)
    # row 0 x positions 0..4: block 0 gives c * 2^48 (= c), blocks 1..3 give s * 2^24 (= s/2 ulp of 1.0)
    w[0] = 0
    w[0, 0, 0], w[0, 1:] = 1, -8
    wd[0] = [0x3C00, 0x0001, 0x0001, 0x0001]                      # 1.0, then the smallest subnormal
    for t, (c, a_hi) in enumerate([(1, [-64, 0, 0]), (1, [-64, -64, -64]), (2, [64, 0, 0]), (-1, [-64, 0, 0]), (0, [0, 0, 0])]):
        a[t] = 0
        a[t, 0, 0] = c
        for b, v in enumerate(a_hi, 1):
            a[t, b] = v
        ad[t] = [0x3C00, 0x0400, 0x0400, 0x0400]                  # 1.0, then the smallest normal
    # expected for row 0: tie -> 1.0 (even), 1 + 1.5 ulp -> 1 + 2 ulp, 2 - 2^-24 -> 2.0 (carry), -(1 - 2^-24), 0
    ad[4] = 0
    w[1], wd[1] = hi, 0x7BFF                                      # largest values and scales
    a[5], ad[5] = 127, 0x7BFF
    return w, wd, a, ad


@pytest.mark.parametrize("bits", [4, 8])
def test_rounding_ties_carry_and_extreme_scales(env, tmp_path, bits):
    w, wd, a, ad = _edge_cases(bits)
    if bits == 4:
        n = (w + 8).astype(np.uint8)
        qs = n[..., :16] | (n[..., 16:] << 4)
    else:
        qs = w.view(np.uint8)
    quant.write_blocks_hex(tmp_path / "w", wd, qs)
    quant.write_blocks_hex(tmp_path / "a", ad, a.view(np.uint8))
    R, nb = wd.shape
    T = ad.shape[0]
    _run(tmp_path, bits, R, nb, T, tmp_path / "w", tmp_path / "a", tmp_path / "y.hex")
    got = np.array([int(x, 16) for x in (tmp_path / "y.hex").read_text().split()], dtype=np.uint32).reshape(T, R)
    expected = quant.matvec_exact(w, wd, a, ad)
    one_ulp = 2.0 ** -23
    assert list(expected[:5, 0]) == [1.0, 1 + 2 * one_ulp, 2.0, -(1 - 2.0 ** -24), 0.0]  # the cases are real
    assert abs(expected[5, 1]) > 1e14  # 65504^2 scales: the 58-bit shift
    assert (got == expected.view(np.uint32)).all(), np.argwhere(got != expected.view(np.uint32))


def test_fp32_ops_and_units_match_hwmath():
    """fp32.vh functions and fp32_units.v (div, sqrt, exp) against hwmath, bit for bit."""
    import sys
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "fp32_vectors.py"), "3", "300"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "mismatches" in r.stdout, r.stdout + r.stderr


def test_layer_blocks_match_hwmath():
    """hdl/layer_blocks.v (rope, silu, dot8, rmsnorm, softmax) against hwmath, bit for bit."""
    import sys
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "layer_vectors.py"), "5", "1"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.count(" 0 mismatches") == 7, r.stdout + r.stderr
