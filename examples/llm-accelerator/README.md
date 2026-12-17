# A small LLM accelerator

The arithmetic of a llama layer, built as an ASIC on sky130A through kiln's LibreLane flow. The target
is a model small enough to keep on chip: `gguf_inspect(chip="sky130A", die_mm2=...)` sizes it, and
`make_test_vectors` plus `compare_vectors` give the per-stage reference the design has to match.

**Status: the Q8_0 matrix-vector engine is verified and built.** `src/qmv.v` computes one projection
row per weight stream, `src/llm_accel.v` is the chip around it, and the design is signed off below.
The chip now includes the layer's residual add: each row's rounded result has one element of a 32-word
residual vector added to it. `src/rmsnorm.v`, `src/rope.v`, `src/fp_exp.v`, `src/softmax.v`,
`src/attn_score.v`, `src/attn_pv.v`, `src/attention_head.v` and `src/silu_mul.v` compute the layer's
norm, rotary embedding, exponential, softmax, a whole attention head and its SwiGLU activation as
verified units, and `fp_mul` and `fp_div` are verified but not yet on the die; the chip top does not
instantiate any of them yet.

| Unit | State |
|---|---|
| `src/fp_mul.v` | passes 2312 vectors against `kiln.hwmath.mul` |
| `src/fp_div.v` | passes 2168 vectors against `kiln.hwmath.div` (normals, near-ties, subnormals, underflow, overflow, powers of two, real activation ratios) |
| `src/fp_add.v` | passes 2434 vectors against `kiln.hwmath.add` (wide exponent spread, exact and near cancellation, ties, a sticky bit that decides a tie, subnormals, saturation); in the chip, `check_qmv.py` compares every row against `matvec_exact` plus a non-zero residual, and dropping the add or selecting the wrong element fails it |
| `src/qmv.v` + `src/llm_accel.v` | passes 149 rows bit-exactly against `kiln.quant.matvec_exact` (48 rows each at 1, 3 and 5 blocks, a directed rounding tie, and four magnitudes that walk every normaliser stage); `compare_vectors` reports `L0.q_proj` rel_err 0 on mini32 |
| `tb/tb_resid.v` | `compare_vectors` reports `L0.resid_attn` rel_err 0 on mini32: the layer's residual add, `embd + attn_out` |
| `src/matvec_block.v` | one 32-row matvec end to end: quantises the activation on chip, streams the weight rows from the host, and `compare_vectors` reports `L0.q_proj` rel_err 0 on mini32, the same value the fixed-activation testbench produces |
| `src/quantize.v` | bit-exact on 14 rows against `kiln.quant.quantize_q8_0` (scales from 1e-3 to 1e3, an fp16-subnormal scale, amax 0, every value at the top of the range) |
| `src/attention_head.v` | bit-exact on 32 cases against `hwmath.attention` for one head and one query: 1 to 8 keys, a query that matches one key exactly, negative value rows; it drives the score, softmax and value units and streams keys and values over one request port |
| `src/silu_mul.v` | bit-exact on 412 pairs against `hwmath.silu_mul` (gates from -88 to 88, the saturating ends, zeros and one-ulp values) |
| `src/attn_score.v` | bit-exact on 37 cases against `hwmath.mul(hwmath.dot8(q, k), scale)`: one score, 16 dimensions in dot8's lane order, then the scale |
| `src/attn_pv.v` | bit-exact on 48 cases against `dot8(p, v[:, d])` for every dimension: 1 to 8 keys, softmax-like, one-hot and uniform probabilities, values from 1e-4 to 1e4 |
| `src/softmax.v` | bit-exact on 80 cases (1 to 16 scores, each with attention-like, wide, all-equal, one-dominant and far-negative distributions) against max, `hwmath.exp`, `dot8` and `hwmath.div` in the reference's order |
| `src/fp_exp.v` | bit-exact on 1217 values against `kiln.hwmath.exp`, which is a fixed float32 sequence this unit repeats operation for operation (softmax arguments, the whole unclamped range, random bit patterns, both clamp boundaries) |
| `src/rope.v` | bit-exact on 299 rows against `kiln.hwmath.rope` (the model's own tables, random angles, magnitudes from 1e-30 to 1e30); `compare_vectors` reports `L0.q_rope` rel_err 0 on mini32 |
| `src/rmsnorm.v` | passes 402 rows against `kiln.hwmath.rmsnorm` (worst relative error 2.8e-7, from the Newton reciprocal square root); `compare_vectors` reports `L0.attn_norm` rel_err 9.2e-8 on mini32 |
| build | sky130A at 20 MHz: see [Signoff](#signoff) |

The suite is thirteen unit checkers plus one integration check: the units each run in a temporary
directory and need only `iverilog`, while `check_llm_layer.py` runs a whole layer against a project's
mini32 vectors and is the only one that needs one, which is the split to keep in mind when judging what
CI can guarantee.

The norm and RoPE stage tests are 32-wide: `rmsnorm.v` takes 32 values and `rope.v` 2 heads of 16, so
they only reproduce against a 32-wide model such as mini32, and `gen_norm.py` and `gen_rope.py` must be
given the same gguf as `make_test_vectors` (against a 64-wide model's vectors the RoPE stage fails at
rel_err 0.19 on index 33, which is the right answer for a 32-wide unit).

## What the chip computes

One row of a Q8_0 matrix-vector per weight stream:

    y = sum_b sumi_b * Mw_b * Ma_b * 2^(Ew_b + Ea_b - 2),   y = round_f32(acc * 2^-48)

which is `kiln.quant.matvec_exact` exactly: integer block dot products, the fp16 scale product, an
exact wide accumulator, and one round-to-nearest-even at the end. The result is bit-identical to the
reference, not "close".

On chip: the activation vector, up to five Q8_0 blocks of 32 int8 (160 values) plus five fp16 scales.
Streamed: the weights, five beats per 32-weight block — the first beat carries the block's fp16 scale
in `w_data[15:0]` with `w_scale` set, the next four carry eight int8 each (element j at
`w_data[8j +: 8]`) — and the beat with `w_last` ends the row. The port is ready/valid (`w_ready`), so a
host holds each beat until the engine takes it.

The arithmetic is pipelined so that no stage carries two multipliers: the scale beat multiplies the
two fp16 mantissas, the four weight beats accumulate the integer block sum, then two fold cycles
compute `psum*mwm` and add it into the accumulator, one cycle normalises and rounds, and two align and
round the residual add. A row of nblk blocks costs `7*nblk + 4` cycles: at 20 MHz a one-block row is
11 cycles (1.8 M rows/s), 32 weights per 11 cycles is 58 MMAC/s, and the weight port peaks at 8 B/cycle
(160 MB/s). Unpipelined, the `psum*Mw*Ma*2^sh`-into-accumulator chain measured 54 ns in sky130A and
set the clock near 12 MHz.

The residual vector is 32 float32 words with its own write port; `r_sel` names the element added to the
row being streamed, latched when `start` arrives. Adding +0 is exact, so a plain matvec is a residual
buffer of zeros, which is what `tb/tb_stage.v` and the FPGA wrapper write.

Not on chip, and not computed by this design: the embedding table, the token loop, and any weight
storage. Every arithmetic unit through a whole attention head is verified and `matvec_block.v` runs a
whole projection with the on-chip quantiser, but the chip top (`llm_accel.v`) still instantiates only
`qmv`, and nothing yet sequences a whole layer. Q4_0 is not implemented (Q8_0 only). The accumulator is
64 bits, so a result whose magnitude exceeds 2^15 (32768) wraps: every real activation is far inside
that, and `check_qmv.py` asserts its vectors stay inside.

Weights are streamed rather than stored because the sky130A OpenRAM macros disable Magic DRC and Netgen
LVS in the flow (`results.signoff.not_run`). A weight store would buy tokens/s and cost the signoff.

## The float32 convention

Every float unit has to agree with `src/kiln/hwmath.py`, which is what the golden vectors and the
hardware both mean by float32: subnormal operands read as zero, a result below 2^-126 flushes to +0,
overflow saturates to +-FLT_MAX, and every zero is +0. Rounding is to nearest, ties to even.

That convention matters for the exponent. A sum of biased exponents is negative for most pairs of
normal inputs, so it has to be held in a signed register and compared as signed. An 11-bit unsigned
exponent wraps a negative sum to a value above 255 and sends it down the overflow path, which looks
like a saturation bug in the datapath rather than an exponent-width bug. `fp_mul.v` and `fp_div.v` both
test underflow before overflow for the same reason.

## Checking a unit

    python examples/llm-accelerator/check_fp_mul.py [rtl-file]
    python examples/llm-accelerator/check_fp_div.py [rtl-file]
    python examples/llm-accelerator/check_fp_add.py [rtl-file]
    python examples/llm-accelerator/check_rmsnorm.py [src-dir]
    python examples/llm-accelerator/check_rope.py [src-dir]
    python examples/llm-accelerator/check_exp.py [src-dir]
    python examples/llm-accelerator/check_softmax.py [src-dir]
    python examples/llm-accelerator/check_attn_score.py [src-dir]
    python examples/llm-accelerator/check_attn_pv.py [src-dir]
    python examples/llm-accelerator/check_silu_mul.py [src-dir]
    python examples/llm-accelerator/check_attention_head.py [src-dir]
    python examples/llm-accelerator/check_quantize.py [src-dir]
    python examples/llm-accelerator/check_qmv.py     [rtl-file]

Each builds a vector set from a fixed seed, writes the expected results with kiln, runs Icarus, and
compares. Needs `iverilog` on `PATH` (LibreLane's nix shell provides it) and kiln importable.

The vector set is the point, and each file says which mistakes its vectors are built to catch. Two
that are easy to miss:

* An exact tie cannot happen in float32 division of two normal operands: it would need a 25-bit odd
  significand `m` with `A = m*B` and both significands below 2^24. So `check_fp_div.py` aims at a
  halfway target and rounds the dividend instead, which lands within one ulp of the tie.
* A tie *can* happen in the block product, and only a directed vector finds it: 97 x 257 x 673 is
  exactly 2^24+1, so two subnormal fp16 scales and a block sum of 97 make the accumulator a tie whose
  kept mantissa is even. `check_qmv.py` includes it; a round-half-up unit returns one ulp more and no
  random vector set would notice.

`check_qmv.py` also walks the normaliser: four sums of 15, 14, 12 and 7 bits need 49, 50, 52 and 57
shifts, so dropping any barrel stage changes one of those rows.

`check_rmsnorm.py` catches a reciprocal square root that stops at the seed (1.7e-3) and a dropped
epsilon (2.1e17 on a row whose sum of squares underflows). It does not distinguish three Newton
iterations from four: both are converged, at 3.1e-7 and 2.8e-7, which is why the threshold is 1e-6
rather than an exact match.

`check_exp.py` also expects exact matches and catches dropping the low half of the ln2 split (758
values) and truncating instead of flooring `x*log2e + 0.5` (377). Dropping the `x < LO` clamp changes
nothing in its 1217 values: the exponent scale already flushes those results to zero, so the clamp is
defensive rather than load-bearing.

The checkers read a dump whose words may be `x` (a DUT that overflowed) as a sentinel rather than
dying on the parse, so a failing mutation is counted instead of crashing the harness, and they map a
NaN relative error to infinity so a run with sentinels does not print `0.000e+00` next to its
mismatches.

`check_silu_mul.py` catches dropping the `+1` in the denominator (261 values), exponentiating `+g`
instead of `-g` (408), and multiplying by the gate instead of the up value (382).

`check_quantize.py` catches truncating instead of rounding to even (13 of 14 rows) and taking the last
element as amax (12). Its first version got the fp16 subnormal shift wrong by thirteen bits, which
showed up only on a row whose scale lands below 6.1e-5: the scale came out 8x too large while every
int8 still matched.

`check_attention_head.py` catches dropping the last key from the scores (448 values) and giving softmax
one score too many (512). Its first version also caught a testbench that advanced the value stream on
the wrong edge: every key then read the next key's row, and the last key read the first value row.

`check_attn_pv.py` catches using one probability for every key (560 values) and a changed fold order
(400). `check_attn_score.py` catches dropping the scale (36 of 37 cases; the one that survives uses
scale 1.0) and folding the dimension index (36).

`check_softmax.py` expects exact matches and catches a missing max pass (240 values, up to 4.5e12), a
denominator that drops the second lane term (352 values), and the divide's operands swapped (623 values).
Its first version also caught an index reuse: the output pass started from the divide's final index and
wrote one element from an unwritten slot.

`check_rope.py` expects exact matches, because the unit repeats the reference's operations, and catches
three sign and index mistakes: adding `x1*sin` where it should subtract it (6.9e3), multiplying by
`sin` where the table holds `cos` (3.0e4), and computing the second output as `x1*c - x0*s` (7.8e3).

`check_fp_add.py` catches four mistakes, each with the vectors that found it: round-half-up (36
vectors), a dropped barrel stage in the normaliser (744), flushing a result that is not below 2^-126
(1), and dropping the alignment sticky (4). The sticky ones are directed: `1 + 2^-25 * (1 + 2^-23)` is
exactly half an ulp plus 2^-48, so without the bits shifted out during alignment it looks like a tie
and rounds the wrong way.

## The model stage check

`tb/tb_stage.v` streams layer 0's `attn_q` weights against the Q8_0-quantised attention norm and dumps
2 positions x 32 rows for `compare_vectors`. The model is generated, not downloaded: `make_mini32.py`
writes a 32-wide one-layer llama with Q8_0 weights (random, fixed seed) and a synthetic 512-token
vocabulary, so the check reproduces from a clean clone. Its tensors are byte-identical to the model
the numbers below were taken from.

    export KILN_WORKSPACE=$PWD/work LIBRELANE_DIR=/path/to/librelane
    python examples/llm-accelerator/make_mini32.py work/mini32.gguf
    kiln call project_init '{"project":"llm-accel","toolchain":"asic","part":"sky130A","top":"llm_accel","template":"empty"}'
    cp examples/llm-accelerator/src/qmv.v examples/llm-accelerator/src/llm_accel.v work/llm-accel/src/
    cp examples/llm-accelerator/tb/tb_stage.v work/llm-accel/tb/
    kiln call make_test_vectors '{"project":"llm-accel","model":"mini32.gguf","tokens":[1,150],"n_generate":0,"layers":[0],"activations":"q8_0"}'
    kiln call simulate '{"project":"llm-accel","timeout_seconds":300}'
    kiln call compare_vectors '{"project":"llm-accel","actual_dir":"build/sim"}'

`make_test_vectors` reports 18 stages and 8 matmuls; `simulate` answers `"verdict": "pass"` with
`PASS dumped 2 x 32 q_proj results`; `compare_vectors` answers `"stages_passed": 1, "rel_err": 0.0`
for `L0.q_proj`, with `"stages_missing": 17` because the chip does not compute the other stages. The
dump starts with `bf6766e2`, which is also the value the FPGA wrapper's testbench checks.

A whole projection, with the activation quantised on chip instead of taken from the vectors:

    kiln call simulate '{"project":"llm-accel","top":"tb_matvec","timeout_seconds":600}'
    kiln call compare_vectors '{"project":"llm-accel","actual_dir":"build/sim"}'

`tb/tb_matvec_block.v` plays host: it answers every `row_req` with that row's scale and four weight
words, and dumps the 32 results. The first row is `bf6766e2`, the value the fixed-activation
testbench produces.

The norm stage runs the same way, with `tb/tb_rmsnorm_stage.v` as `sim_top` (`tb_norm`) and
`gen_norm.py` writing the model's norm weights, which `make_test_vectors` does not emit:

    python examples/llm-accelerator/gen_norm.py work/mini32.gguf work/llm-accel/vectors 0
    cp examples/llm-accelerator/src/rmsnorm.v work/llm-accel/src/
    cp examples/llm-accelerator/tb/tb_rmsnorm_stage.v work/llm-accel/tb/
    kiln call simulate '{"project":"llm-accel","top":"tb_norm","timeout_seconds":300}'
    kiln call compare_vectors '{"project":"llm-accel","actual_dir":"build/sim"}'

RoPE runs the same way, from the reference `q_proj` rows and the model's tables:

    python examples/llm-accelerator/gen_rope.py work/mini32.gguf work/llm-accel/vectors 2
    cp examples/llm-accelerator/src/rope.v work/llm-accel/src/
    cp examples/llm-accelerator/tb/tb_rope_stage.v work/llm-accel/tb/
    kiln call simulate '{"project":"llm-accel","top":"tb_rope_stage","timeout_seconds":300}'
    kiln call compare_vectors '{"project":"llm-accel","actual_dir":"build/sim"}'

The dump goes to `build/sim` rather than `build/sim/dump` because `simulate` recreates `build/sim` and
`$fopen` cannot create the missing subdirectory, so `compare_vectors` needs `actual_dir="build/sim"`.

## Running it on an FPGA

`fpga/fpga_top.v` is a bring-up wrapper for the same RTL: constant ROMs hold one Q8_0 row of weights and
one activation vector, and a `go` pulse runs the whole protocol and latches the result on `y`, with
`done`/`busy` handshakes. It zeroes the residual buffer first, so it prints PASS after 72 cycles.

    iverilog -g2012 -o sim src/qmv.v src/llm_accel.v fpga/fpga_top.v fpga/tb_fpga.v && ./sim

The same four files are a kiln project with `toolchain` `ecp5` (or `vivado`), top `fpga_top`. Set
`sim_top` to `tb_fpga`: kiln looks for a testbench module named `tb` by default, so without it
`simulate` answers `Unable to find the root module "tb"`.

    export KILN_WORKSPACE=$PWD/work
    kiln call project_init '{"project":"fpga","toolchain":"ecp5","part":"25k-CABGA256-6","top":"fpga_top","template":"empty"}'
    cp examples/llm-accelerator/src/qmv.v examples/llm-accelerator/src/llm_accel.v \
       examples/llm-accelerator/fpga/fpga_top.v work/fpga/src/
    cp examples/llm-accelerator/fpga/tb_fpga.v work/fpga/tb/
    kiln call set_config '{"project":"fpga","updates":{"sim_top":"tb_fpga"}}'
    kiln call simulate '{"project":"fpga","timeout_seconds":300}'

which answers `"verdict": "pass"` with `PASS y = bf6766e2 == bf6766e2 after 72 cycles`.

No bitstream is generated in this orb: nextpnr is not installed and there is no Vivado, so `build` for
the FPGA project was not run. On a board the wrapper is a one-shot demo; a real host interface (UART or
SPI feeding the weight stream) is the next step.

## Streaming weights over a UART

`fpga/uart_top.v` makes the FPGA demo host-driven: an 8N1 receiver and transmitter (`CLKS_PER_BIT` 434
is 115200 baud at 50 MHz), nothing preloaded, and the result sent back over the wire.

Every command is twelve bytes, LSB first: a command byte, three argument bytes, then eight data bytes.

    01  weight beat    a0 = flags (bit 0 = w_scale, bit 1 = w_last), data = eight int8 weights
    02  activation     a0 = word 0..19, data = eight int8 values
    03  act scale      a0 = block 0..4, data[0..1] = the fp16 scale
    04  start          a0 = residual element to add
    05  residual       a0 = word 0..31, data[0..3] = float32
    result             'CC' then the float32, four bytes LSB first

`fpga/tb_uart.v` loads a vector, streams one row of mini32's `attn_q` and checks the value that comes
back:

    kiln call simulate '{"project":"llm-accel-uart","timeout_seconds":600}'

which answers `"verdict": "pass"` with `PASS y = bf6766e2 over UART`. With the transmitter in, the
design is about 5k LUT4 and 2.2k flip-flops on ECP5, the same as the ROM wrapper.

Two testbench bugs are worth remembering, because both looked like protocol failures: a task that
shared the caller's loop variable clobbers its counter and runs the frame loops wild, and a
transmitter that drives each bit at the start of its period needs a ninth transition for bit 7, or the
stop bit starts one bit early.

## Signoff: the layer top (10 MHz)

`llm_layer.v` — the whole layer, seven projections, two attention heads, norm, RoPE, softmax and
SwiGLU — built with `build(until="bitstream")` at `clock_mhz` 10 on sky130A, `FP_CORE_UTIL` 30, no
macros, and these `asic` settings: `GRT_ANTENNA_REPAIR_JUMPER_ONLY` true and `DRT_ANTENNA_REPAIR_ITERS` 6
(without them the flow dies in antenna repair — see the ASIC section).

| | |
|---|---|
| Clock | 10 MHz (100 ns period), `clock_mhz` 10 |
| Die / core | 2346.975 x 2357.695 um (5.533 mm^2) / 5.451 mm^2 |
| Instances | 1,171,608: 271,251 standard cells (27,537 sequential), 900,357 fill, 77,830 tap, 2,527 antenna; 2.317 mm^2 of cell area |
| Setup | met at tt and ff (+47.7 to +50.3 ns tt, +66.8 to +68.6 ns ff); **missed at max_ss (-2.741 ns) and nom_ss (-0.372 ns)**, TNS -140.9 ns over 151 endpoints; min_ss passes at +2.03 ns. fmax_ss is about 9.7 MHz |
| Hold | WHS 0 (met) at all nine corners, worst slack +0.0547 ns |
| DRC | Magic 0, KLayout 0 (257 rules), router 0 |
| LVS | 0 errors, 0 unmatched devices, nets or pins; Netgen reports "Circuits match uniquely" |
| Antenna | 0 violating nets, 0 violating pins (2,527 antenna diodes); `manufacturability.antenna` Passed |
| XOR | 0 differences between the Magic and KLayout streamouts |
| Power | 24.01 mW at nom_tt_025C_1v80 (typical); 19.95 mW (min_ss) to 28.27 mW (max_ff) across the nine corners |
| Slew / cap / fanout | 51,651 / 569 / 585 violations, reported and not part of signoff |

`power__total` in `metrics.json` is the max_ff corner, 28.27 mW, not the typical figure: the 24.01 mW
above is nom_tt from `<sta-step>/nom_tt_025C_1v80/power.rpt`. Same rule as the pin-level design below.

This design replaces the one-hot stream pointer in the attention read. Before it (commit 6d0d4b7) the
same layer closed at 5.548 mm^2 with ss WNS -13.67 ns, TNS -3.08 us over 768 endpoints and fmax_ss about
8.8 MHz; the 6-bit stream index drove every read mux in k0/k1/v0/v1 (~18k loads), so the resizer answered
with a buffer chain worth 8 ns at ss before any logic. The 128-bit one-hot walker costs 128 flops and an
AND/OR tree (cells 270,325 -> 271,251, die slightly smaller) and moves the worst path off the mux: what
remains is ~80 ns of `attn_score` multiply-add after `ah_data`, so the next change is a pipeline register
on `ah_data` with a stall, or a faster mantissa adder in `fp_add`. The walker assumes exactly 64 stream
slots per head — slots 0..63 head 0, 64..127 head 1 — so a stray extra request reads zero rather than X.

The ss shortfall is one mux, not the arithmetic. The worst path is `att_idx[0]`, one bit of the
attention stream counter, driving the head's `ah_data` 4-way 32-entry 32-bit read: about 18k loads,
which the resizer answers with a chain of eight buffers costing 8 ns at ss before any logic. The fix
is a one-hot registered select or a real memory for k/v, and it is outstanding; the arithmetic units
are bit-exact and the flow reaches DRC, LVS and antenna clean, so this is a performance defect with a
known cause rather than an unfinished design.

GDS `runs/run/final/gds/llm_layer.gds`, 367,545,850 bytes, sha256
`c32d8b99a661b736aac19d486f28230d10d1fd9a81a2ecd91c47074600e7ed88`; read back from the file: top cell
`llm_layer`, 137 cells, 1 nm database unit, 2346.975 x 2357.695 um, 56,184,939 shapes. The previous
design's GDS (6d0d4b7) was `073f4b9c…`, and an earlier run of *that* netlist produced the same size with
456 differing bytes, all BGNSTR creation/modification timestamps, with a byte-identical DEF — so
place-and-route is deterministic and the GDS hash is not, which is worth knowing before anyone treats a
GDS hash as a design identity.

`shuttle_check` against `chipignite/user_project_wrapper` passes pdk, flow, gds and signoff (DRC, LVS,
antenna); it fails timing (the ss shortfall above), `die_size` (the check wants exactly the wrapper's
2920 x 3520 um box; this die is 2350 x 2361 um, inside the slot's area but not its shape) and
`top_module` (the top is `llm_layer`, not `user_project_wrapper`). Fitting the slot is necessary but
not sufficient: this top takes a streaming weight bus from a host, so it needs a Caravel shell and a
bus bridge over SPI or similar, neither of which exists yet.

## Signoff: the pin-level design (20 MHz)

Built with `kiln call build '{"project":"llm-accel","until":"bitstream"}'` at `clock_mhz` 20 on
sky130A, `FP_CORE_UTIL` 30, no macros.

| | |
|---|---|
| Clock | 20 MHz (50 ns period), `clock_mhz` 20 |
| Die / core | 881.93 x 892.65 um (0.787 mm^2) / 0.758 mm^2, 40.1% utilization |
| Standard cells | 36,493 (2,973 sequential), 303,796 um^2 of cell area |
| Power (nom_tt_025C_1v80) | 11.66 mW total: 7.46 mW internal, 4.20 mW switching, 0.48 uW leakage (13.70 mW at max_ff_n40C_1v95, the worst corner) |
| Setup | WNS 0 (met) at all nine corners; worst slack +2.08 ns (max_ss_100C_1v60), +23.68 ns (max_tt), +29.75 ns (max_ff) |
| Hold | WHS 0 (met) at all nine corners; worst slack +0.087 ns (max_ff_n40C_1v95), +0.88 ns (max_ss) |
| DRC | Magic 0, KLayout 0, router 0 |
| LVS | 0 errors, 0 unmatched devices, nets or pins |
| Antenna | 0 violating nets, 0 violating pins, 56 antenna cells inserted |
| Slew / cap / fanout | 5877 / 20 / 46 violations at max_ss_100C_1v60 (445 / 4 / 46 at nom_tt, and 4 cap at max_ff) |

`power__total` in `metrics.json` is a single corner, not a summary: in this run it is
max_ff_n40C_1v95 (13.70 mW), while the table's 11.66 mW is nom_tt from
`<sta-step>/nom_tt_025C_1v80/power.rpt`. Never quote it as "the" power without naming the corner;
reading it as a nom_tt figure is how an earlier version of this table reported the fast corner as the
typical one.

The GDSII is `build/librelane/runs/run/final/gds/`. Gate-level simulation of that routed netlist
(`simulate(gate_level="functional")`) reproduces the same `L0.q_proj` values, `rel_err 0.0`.

`shuttle_check` against `chipignite/user_project_wrapper` passes the pdk, flow, gds, signoff (DRC /
LVS / antenna) and timing checks. It fails `die_size` and `top_module`: the check wants exactly the
wrapper's 2920 x 3520 um die named `user_project_wrapper`, and this is a pin-level design 0.787 mm^2 in
area, well inside the slot but not packaged as a Caravel user project (which also needs the fixed
38-GPIO pinout and a pad ring).


## The residual add

`src/fp_add.v` is the adder the layer needs: `resid_attn = embd + attn_out`, one add per element.
`tb/tb_resid.v` drives it with the two reference vectors and dumps `L0.resid_attn.hex`, which
`compare_vectors` scores at rel_err 0:

    kiln call simulate '{"project":"llm-accel","top":"tb_resid","timeout_seconds":300}'
    kiln call compare_vectors '{"project":"llm-accel","actual_dir":"build/sim"}'

The adder is not in the chip top yet, so the signoff numbers below are still the matvec-only design;
putting it on the die means a new top and a new build.

Two details cost real time and are worth keeping:

* The exponent is `E - k`, where `k` is the normaliser's net shift and is -1 when the sum carries. Mixing
  an unsigned operand into that sum makes Verilog zero-extend `k`, so -1 reads as 127 and every carried
  result lands 128 exponents too low. Every operand in that expression has to stay signed.
* Alignment shifts the smaller significand right, and the bits that fall off the bottom decide ties.
  Folding them into bit 0 as a sticky bit is enough because a large left shift can only follow equal
  exponents, where nothing was shifted out and the difference is exact.

## Next

1. Wire `rmsnorm.v` and `rope.v` into the chip top and rebuild, so the signoff covers it.
2. Attention's last step: the probability-times-value matvec, which needs the scores and probabilities
   from `softmax.v` plus a streamed value row per key.
3. Integrate the adder into the chip top and rebuild, so the signoff covers it.
4. Weight storage in SRAM, if a build without DRC/LVS is acceptable, or a wider weight port.
