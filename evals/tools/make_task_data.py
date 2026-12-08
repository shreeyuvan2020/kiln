"""Writes the hidden test vectors of the LLM-flavoured tasks (t09, t10) from the Q8_0 tensors of tests/fixtures/tiny_llama.gguf.
Run once; the outputs are committed. The Python models here are the oracle for those tasks.   usage: python make_task_data.py"""
import random
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "evals" / "tasks"


def q8_ints(name: str) -> np.ndarray:
    """The int8 quants of a Q8_0 tensor, block by block (34-byte blocks: fp16 scale, 32 int8)."""
    t = next(t for t in gguf.GGUFReader(ROOT / "tests/fixtures/tiny_llama.gguf").tensors if t.name == name)
    raw = np.frombuffer(t.data.tobytes(), dtype=np.uint8).reshape(-1, 34)
    return raw[:, 2:].view(np.int8).reshape(-1)


def hexw(vals, width_bits):
    n = (width_bits + 3) // 4
    return "\n".join(f"{int(v) & ((1 << width_bits) - 1):0{n}x}" for v in vals) + "\n"


def dot4():
    a, b = q8_ints("output.weight"), q8_ints("blk.0.attn_q.weight")
    n = 480
    A = [int(x) for x in a[: 4 * n]]
    B = [int(x) for x in b[: 4 * n]]
    # edge cases first: all -128 (the largest sum, 65536), all 127, mixed extremes, zeros
    edges = [([-128] * 4, [-128] * 4), ([127] * 4, [127] * 4), ([-128, 127, -128, 127], [127, -128, 127, -128]), ([0] * 4, [5] * 4), ([-1] * 4, [127] * 4)]
    av, bv = [], []
    for ea, eb in edges:
        av.append(ea); bv.append(eb)
    for i in range(n):
        av.append(A[4 * i:4 * i + 4]); bv.append(B[4 * i:4 * i + 4])
    pack = lambda q: sum((int(x) & 0xFF) << (8 * i) for i, x in enumerate(q))
    exp = [sum(x * y for x, y in zip(p, q)) for p, q in zip(av, bv)]
    h = TASKS / "t09_int8_dot4" / "hidden"
    h.mkdir(parents=True, exist_ok=True)
    (h / "a.hex").write_text(hexw([pack(q) for q in av], 32))
    (h / "b.hex").write_text(hexw([pack(q) for q in bv], 32))
    (h / "exp.hex").write_text(hexw(exp, 18))
    print("dot4", len(exp), "vectors; extremes", min(exp), max(exp))


def dot8():
    a, b = q8_ints("output.weight"), q8_ints("blk.0.attn_q.weight")
    n = 485
    A = [int(x) for x in a[8 * 16: 8 * (16 + n)]]
    B = [int(x) for x in b[8 * 16: 8 * (16 + n)]]
    edges = [([-128] * 8, [-128] * 8), ([127] * 8, [127] * 8), ([-128, 127] * 4, [127, -128] * 4), ([0] * 8, [5] * 8)]
    av, bv = [e[0] for e in edges], [e[1] for e in edges]
    for i in range(n - len(edges)):
        av.append(A[8 * i:8 * i + 8]); bv.append(B[8 * i:8 * i + 8])
    pack = lambda q: sum((int(x) & 0xFF) << (8 * i) for i, x in enumerate(q))
    exp = [sum(x * y for x, y in zip(p, q)) for p, q in zip(av, bv)]
    h = TASKS / "t15_dot8_80mhz" / "hidden"
    h.mkdir(parents=True, exist_ok=True)
    (h / "a.hex").write_text(hexw([pack(q) for q in av], 64))
    (h / "b.hex").write_text(hexw([pack(q) for q in bv], 64))
    (h / "exp.hex").write_text(hexw(exp, 19))
    print("dot8", len(exp), "vectors; extremes", min(exp), max(exp))


def requant_model(acc, mult, shift):
    p = acc * mult
    mag = (abs(p) + (1 << (shift - 1))) >> shift          # round half away from zero
    q = -mag if p < 0 else mag
    return max(-128, min(127, q))


def requant():
    rnd = random.Random(7)
    cases = [(3, 1, 1), (-3, 1, 1), (5, 1, 1), (-5, 1, 1), (1, 1, 1), (-1, 1, 1), (0, 65535, 31), (2**31 - 1, 65535, 1), (-2**31, 65535, 1),
             (2**31 - 1, 65535, 31), (-2**31, 65535, 31), (127, 1, 0 + 1), (255, 1, 1), (257, 1, 1), (-257, 1, 1), (-255, 1, 1),
             (1000, 16384, 17), (-1000, 16384, 17), (12345, 100, 12), (-12345, 100, 12), (65535, 1, 8), (-65535, 1, 8)]
    # realistic: dot products of Q8_0 blocks, requantised with random scale / shift
    a, b = q8_ints("output.weight"), q8_ints("blk.0.attn_q.weight")
    for i in range(400):
        acc = int(sum(int(x) * int(y) for x, y in zip(a[32 * i:32 * i + 32], b[32 * i:32 * i + 32])))
        cases.append((acc, rnd.randrange(1, 65536), rnd.randrange(10, 26)))
    for _ in range(100):
        cases.append((rnd.randrange(-2**31, 2**31), rnd.randrange(0, 65536), rnd.randrange(1, 32)))
    h = TASKS / "t10_requant" / "hidden"
    h.mkdir(parents=True, exist_ok=True)
    (h / "acc.hex").write_text(hexw([c[0] for c in cases], 32))
    (h / "mult.hex").write_text(hexw([c[1] for c in cases], 16))
    (h / "shift.hex").write_text(hexw([c[2] for c in cases], 5))
    (h / "exp.hex").write_text(hexw([requant_model(*c) for c in cases], 8))
    sat = sum(1 for c in cases if abs(requant_model(*c)) >= 127)
    print("requant", len(cases), "vectors;", sat, "saturate")


if __name__ == "__main__":
    dot4()
    dot8()
    requant()
