"""Check qmv.v / llm_accel against kiln's quant.matvec_exact, block for block.

    python examples/llm-accelerator/check_qmv.py

Needs iverilog on PATH and kiln importable. Each row is one start on the weight stream, so a mismatch
is a whole row: the exact integer block product and the single float32 rounding both have to agree.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from kiln import hwmath as hm
from kiln import quant

HERE = Path(__file__).parent
RTL = [HERE / "src" / "qmv.v", HERE / "src" / "fp_add.v", HERE / "src" / "llm_accel.v"]
if len(sys.argv) > 1:                     # check a mutated or alternative engine
    RTL[0] = Path(sys.argv[1])
TB = HERE / "tb" / "tb_qmv.v"


def fp16_bits(x):
    return np.asarray(x, np.float16).view(np.uint16)


def scales(rng, n):
    """fp16 scales in a realistic band, plus the extremes that exercise the fp16 decode.

    The band keeps |y| below 2^15, the range of the engine's 64-bit accumulator (|y| < 2^15); run_case
    asserts that, so a wider band fails loudly instead of quietly testing accumulator wrap.
    """
    v = (2.0 ** rng.uniform(-8, -4, n)) * np.where(rng.random(n) < 0.5, -1.0, 1.0)
    v = v.astype(np.float16)
    if n >= 4:
        v[0] = np.float16(2.0 ** -8)      # smallest value in the band
        v[1] = np.float16(2.0 ** -14)     # subnormal fp16: mantissa without the implicit 1
        v[2] = np.float16(-2.0 ** -4)
        v[3] = np.float16(2.0 ** -4)
    return fp16_bits(v)


def beats(row, d):
    """72-bit stream words for one row: scale beat then four weight beats per block."""
    out = []
    for b in range(row.shape[0]):
        out.append((1 << 64) | int(d[b]))
        for w in range(4):
            word = 0
            for j in range(8):
                word |= (int(row[b, w * 8 + j]) & 0xFF) << (8 * j)
            out.append(word)
    out[-1] |= 1 << 65                    # w_last on the row's final weight beat
    return out


def run_case(rng, nb, rows, fixed=None):
    if fixed is None:
        w = rng.integers(-127, 128, (rows, nb, 32)).astype(np.int8)
        w_d = scales(rng, rows * nb).reshape(rows, nb)
        a = rng.integers(-127, 128, (1, nb, 32)).astype(np.int8)
        a_d = scales(rng, nb).reshape(1, nb)
    else:
        w, w_d, a, a_d = fixed
    # a residual vector on chip: row r adds res[r % 32], exactly as the testbench selects it
    res = (rng.standard_normal(32) * 2.0).astype(np.float32)
    want = quant.matvec_exact(w, w_d, a, a_d)[0]
    want = hm.add(want, res[np.arange(rows) % 32])
    if np.abs(want).max() >= 2 ** 15:
        sys.exit(f"FAIL: reference |y| = {np.abs(want).max():.0f} is outside the engine's 2^15 range")

    words = []
    for r in range(rows):
        words += beats(w[r], w_d[r])
    aq = [0] * 20
    for b in range(nb):
        for k in range(4):
            aq[4 * b + k] = int.from_bytes(a[0, b, 8 * k:8 * k + 8].astype(np.uint8).tobytes(), "little")
    ad = [int(v) for v in a_d[0]] + [0] * (5 - nb)

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "w.hex").write_text("".join(f"{x:018x}\n" for x in words))
        (d / "aq.hex").write_text("".join(f"{x:016x}\n" for x in aq))
        (d / "ad.hex").write_text("".join(f"{x:04x}\n" for x in ad))
        (d / "r.hex").write_text("".join(f"{int(v):08x}\n" for v in res.view(np.uint32)))
        subprocess.run(["iverilog", "-g2012", f"-DNROW={rows}", f"-DNBLK={nb}", "-o", "sim",
                        *[str(f) for f in RTL], str(TB)], cwd=d, check=True)
        out = subprocess.run([str(d / "sim")], cwd=d, capture_output=True, text=True, check=True).stdout
        got = [int(x, 16) for x in (d / "dump.hex").read_text().split()]
    if "PASS" not in out:
        sys.exit(f"FAIL: testbench did not pass for nblk={nb}:\n{out}")
    bad = [i for i in range(rows) if got[i] != int(want[i].view(np.uint32))]
    if bad:
        i = bad[0]
        print(f"FAIL: nblk={nb}: {len(bad)} of {rows} rows differ; first row {i}: "
              f"got {got[i]:08x} want {int(want[i].view(np.uint32)):08x} ({want[i]!r})")
        return False
    print(f"PASS nblk={nb}: {rows} rows match quant.matvec_exact")
    return True


def tie_case():
    """One row whose exact block sum is 2^24+1: guard 1, sticky 0, so nearest-even rounds down.

    Both fp16 scales are subnormal (exponent field 0, E = 1): Mw = 257 (0x0101), Ma = 673 (0x02a1), and
    the integer block sum is 97, because 97 * 257 * 673 = 16777217 = 2^24 + 1. With shift 0 the
    accumulator is exactly 2^24+1, and the 24-bit result is a tie whose kept mantissa is even. A
    round-half-up unit returns one ulp more, which no random vector set would notice.
    """
    w = np.zeros((1, 1, 32), np.int8)
    w[0, 0, 0] = 1
    w_d = np.array([[0x0101]], np.uint16)
    a = np.zeros((1, 1, 32), np.int8)
    a[0, 0, 0] = 97
    a_d = np.array([[0x02A1]], np.uint16)
    return w, w_d, a, a_d


def tiny_cases():
    """Four one-row cases that walk every barrel-shift stage of the normaliser.

    Both fp16 scales are subnormal and equal to 2^-24 (bits 0x0001), so Mw = Ma = 1 and shift = 0: the
    accumulator is just the integer block sum. Sums of 32385, 16129, 4064 and 127 are 15, 14, 12 and 7
    bits wide, so normalising them takes 49 (32+16+1), 50 (32+16+2), 52 (32+16+4) and 57
    (32+16+8+1) shifts. A stage that is silently dropped changes the exponent on exactly one of these
    rows, which a power-of-two magnitude would hide.
    """
    cases = []
    for val, first in ((8, 7), (4, 3), (1, 1), (0, 1)):
        a = np.zeros((1, 1, 32), np.int8)
        a[0, 0, :] = val
        a[0, 0, 0] = first
        w = np.full((1, 1, 32), 127, np.int8)
        cases.append((w, np.array([[0x0001]], np.uint16), a, np.array([[0x0001]], np.uint16)))
    return cases


def main():
    rng = np.random.default_rng(7)
    ok = all(run_case(rng, nb, 48) for nb in (1, 3, 5))
    ok = run_case(rng, 1, 1, tie_case()) and ok
    for case in tiny_cases():
        ok = run_case(rng, 1, 1, case) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
