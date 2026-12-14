# A small LLM accelerator

The arithmetic of a llama layer, built as an ASIC on sky130A through kiln's LibreLane flow. The target
is a model small enough to keep on chip: `gguf_inspect(chip="sky130A", die_mm2=...)` sizes it, and
`make_test_vectors` plus `compare_vectors` give the per-stage reference the design has to match.

**Status: one unit of the datapath exists.** `src/fp_mul.v` is verified; the divider, the Q8_0
matrix-vector unit, the layer state machine and the chip-level RTL are not written. Nothing has been
built with LibreLane, so there is no area, power, timing, DRC or LVS figure for any of it.

| Unit | State |
|---|---|
| `src/fp_mul.v` | passes 2312 vectors against `kiln.hwmath.mul` (normals, exact ties, subnormals, underflow, overflow, powers of two) |
| divider | not written |
| Q8_0 matrix-vector | not written; its target is `kiln.quant.matvec_exact` |
| layer / system | not written |

## The float32 convention

Every unit has to agree with `src/kiln/hwmath.py`, which is what the golden vectors and the hardware
both mean by float32: subnormal operands read as zero, a result below 2^-126 flushes to +0, overflow
saturates to +-FLT_MAX, and every zero is +0. Rounding is to nearest, ties to even.

That convention matters for the exponent. A sum of biased exponents is negative for most pairs of
normal inputs, so it has to be held in a signed register and compared as signed. An 11-bit unsigned
exponent wraps a negative sum to a value above 255 and sends it down the overflow path, which looks
like a saturation bug in the datapath rather than an exponent-width bug. `fp_mul.v` tests underflow
before overflow for the same reason.

## Checking a unit

    python examples/llm-accelerator/check_fp_mul.py [rtl-file]

It builds a vector set from a fixed seed, writes the expected results with `kiln.hwmath`, runs Icarus,
and requires exactly one pipeline offset to match every vector. Needs `iverilog` on `PATH` (LibreLane's
nix shell provides it) and kiln importable.

The vector set is the point: random pairs alone do not catch a rounding bug. The exact ties, the
subnormal pairs (`0x92000000 x 0x8a800000`, whose product is far below the smallest float32 and must
be 0), and the overflow pairs are what discriminate. As a control, the pre-fix version of the
multiplier fails this check on its first five vectors.

The reported offset is the harness's own: a vector driven before an edge has its product after the
next one, so the multiplier is two stages deep but the dump offset is one.

## Next

1. A divider with the same rounding, checked the same way.
2. The Q8_0 matrix-vector unit against `quant.matvec_exact`: integer block dot products, one float32
   round at the end.
3. The layer: RMSNorm, RoPE, softmax, SwiGLU on the float units, checked stage by stage with
   `compare_vectors`.
4. `build(until="bitstream")` and `shuttle_check`.
