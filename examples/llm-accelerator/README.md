# A small LLM accelerator

The arithmetic of a llama layer, built as an ASIC on sky130A through kiln's LibreLane flow. The target
is a model small enough to keep on chip: `gguf_inspect(chip="sky130A", die_mm2=...)` sizes it, and
`make_test_vectors` plus `compare_vectors` give the per-stage reference the design has to match.

**Status: a whole llama layer position is verified and built.** `src/llm_layer.v` sequences the layer
end to end for mini32's position 1 (32 wide, two heads of 16, two keys): RMSNorm, seven Q8_0
projections with streamed weights, RoPE, two attention heads, SwiGLU and both residual adds.
`check_llm_layer.py` matches the reference `L0.out` row bit-exactly over 7857 cycles, and the layer top
is signed off on sky130A at 10 MHz below. The smaller pin-level design (`src/llm_accel.v` around
`src/qmv.v`, one Q8_0 matrix-vector row with the residual add) is signed off at 20 MHz. A Caravel
`shuttle/user_project_wrapper.v` with the standard 38-GPIO/wishbone pinout and a wishbone bridge is
signed off at 10 MHz too; `shuttle_check` reports `ready: true` with every check passing
(`pad_ring_and_seal_ring` is not checked by kiln). Every arithmetic unit the layer uses is on that
die: `fp_div` is instantiated by softmax, silu_mul and
quantize; `fp_mul_core` and `fp_add_core` are instantiated throughout; `qmv.v` uses `fp_add`'s
`fp_add_align`/`fp_add_norm` functions. The pipelined `fp_mul` and `fp_add` tops are verified units
used only by their checkers.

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
| `src/llm_layer.v` | one llama layer position end to end (mini32: 32 wide, two heads of 16, two keys): `check_llm_layer.py` matches `L0.out` position 1 bit-exactly over 7857 cycles; signed off at 10 MHz |
| `shuttle/user_project_wrapper.v` + `shuttle/wishbone_bridge.v` | Caravel port list + wishbone bridge around `llm_layer` at the chipIgnite 2920 x 3520 um die: `check_shuttle.py` matches `L0.out` position 1 at 0.000e+00; 10 MHz signoff below; `shuttle_check` ready |
| build | sky130A: `llm_layer.v` and `shuttle/user_project_wrapper.v` at 10 MHz, `llm_accel.v` at 20 MHz — see [Signoff](#signoff); ECP5 bitstreams for the UART host interface are in [Running it on an FPGA](#running-it-on-an-fpga) |

The suite is thirteen unit checkers plus two integration checks: the units each run in a temporary
directory and need only `iverilog`, while `check_llm_layer.py` and `check_shuttle.py` run the layer and
the Caravel wishbone wrapper against a project's mini32 vectors and are the ones that need one, which
is the split to keep in mind when judging what CI can guarantee.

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

### The layer top

`llm_layer.v` computes one position of mini32's layer 0 end to end. The host writes the input row `x`
(32 float32), position 0's roped `k` and `v` rows (32 each), both norm weight vectors, the RoPE table
for the position and the attention scale, then pulses `start`; the layer streams the seven weight
tensors over the same `row_req`/`row_idx`/`w_valid` port, `phase` naming the tensor (Q, K, V, O, G, U,
D), and writes the 32 output words on `y_valid`/`y_addr`/`y_data`. It runs RMSNorm, all seven Q8_0
projections (`matvec_block` with the on-chip quantiser and residual add), RoPE on q and k, two heads of
16 over two keys through `attention_head` (score, softmax, probability-times-value), SwiGLU, and the
two residual adds. On mini32 its output matches the reference `L0.out` row 1 at 0.000e+00 over 7857
cycles (`check_llm_layer.py`). It is one position of a two-token layer: position 0's k and v are inputs,
not computed; the weights are streamed, not stored; the token loop and embedding table are outside the
design; and the model is 32-wide (mini32), not stories260K.

Not on chip, and not computed by this design: the embedding table, the token loop, position 0, and any
weight storage. The pin-level chip top (`llm_accel.v`) instantiates only `qmv` and the residual add;
`llm_layer.v` is the top that sequences a whole layer position and is what the 10 MHz signoff covers.
Q4_0 is not implemented (Q8_0 only). The accumulator is 64 bits, so a result whose magnitude exceeds
2^15 (32768) wraps: every real activation is far inside that, and `check_qmv.py` asserts its vectors
stay inside.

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

The ROM wrapper is a one-shot demo and is checked in simulation only. The host-driven UART wrapper
below is the one with an ECP5 bitstream; it also has an Icepi Zero pinout.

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

which answers `"verdict": "pass"` with `PASS y = bf6766e2 over UART`. The same engine at 50 MHz is
not timing-closed: the first Icepi Zero build (before the PLL, with `clk25 = clk`) gave 35.90 MHz
(slack -7.858 ns against 50 MHz) at 6,412 LUT4 and 2,348 flip-flops. The Icepi Zero top below runs the
same engine at 25 MHz.

### Icepi Zero (ECP5-25F) bitstream

`fpga/icepi_top.v` is the board top for the Icepi Zero v1.3/v1.4 (LFE5U-25F-6BG256C): the 50 MHz
oscillator on M1 feeds `pll25` (an `EHXPLLL` generated by `ecppll`, 50 -> 25 MHz), `button[0]` on C4
is the active-low reset (through the PLL lock), the FTDI FT231X is `usb_rx` K16 and `usb_tx` K15, and
the LEDs show `done` and the low four result bits. `CLKS_PER_BIT` is 217, which is 115200 baud at
25 MHz. `fpga/icepi-zero.lpf` takes the pins from the board's `gateware/v1.4/icepi-zero-v1_4.lpf`.

    kiln call project_init '{"project":"llm-accel-icepi","toolchain":"ecp5","part":"25k-CABGA256-6","top":"icepi_top","template":"empty"}'
    cp examples/llm-accelerator/src/{fp_add,llm_accel,qmv,uart_rx,uart_tx}.v \
       examples/llm-accelerator/fpga/{uart_top,icepi_top,pll25}.v work/llm-accel-icepi/src/
    cp examples/llm-accelerator/fpga/tb_uart.v work/llm-accel-icepi/tb/
    cp examples/llm-accelerator/fpga/icepi-zero.lpf work/llm-accel-icepi/constraints/
    kiln call set_config '{"project":"llm-accel-icepi","updates":{"defines":{"ICEPI":1},"sim_top":"tb_uart"}}'
    kiln call simulate '{"project":"llm-accel-icepi","timeout_seconds":300}'
    kiln call build '{"project":"llm-accel-icepi","until":"bitstream","timeout_seconds":1200,"wait_seconds":1200}'

`ICEPI` makes `tb_uart.v` instantiate `icepi_top` (with `btn_n = ~rst` and a check of the LED mapping)
instead of `uart_top`; simulation bypasses the PLL because `SYNTHESIS` is not defined. It reports
`PASS y = bf6766e2 over UART`. The build reports:

| | |
|---|---|
| Clock | 25 MHz `clk25` from the 50 MHz PLL input; fmax 35.69 MHz, slack **+11.982 ns**, met |
| Resources | 6,404 `TRELLIS_COMB` (26.37%), 2,348 `TRELLIS_FF` (9.67%), 13 `MULT18X18D` (46.43%), 1 `EHXPLLL`, 9 `TRELLIS_IO` (4.57%) |
| Pins | 9 assigned from `constraints/icepi-zero.lpf` |
| Bitstream | `build/icepi_top.bit`, 192,514 bytes, sha256 `f377e34271020900242e6bf63b0ef23fbf8b9edf3b259d74d4562eb5cfc2209e` |

The LPF's `FREQUENCY PORT "clk" 50 MHZ` constrains the oscillator input, and nextpnr derives the
25 MHz constraint on `clk25` from the PLL configuration (50 MHz in, 25 MHz out). `clock_mhz` is unset
in this project and does not move that constraint: running nextpnr with `--freq 12` still reports
`clk25` at 25 MHz.

This bitstream has not been run on a board: `openFPGALoader` is not installed in this orb, so
programming was not tried. The pinout is for Icepi Zero v1.3/v1.4; v1.0/v1.1 move the oscillator to
M2 and change other pins.

Two testbench bugs are worth remembering, because both looked like protocol failures: a task that
shared the caller's loop variable clobbers its counter and runs the frame loops wild, and a
transmitter that drives each bit at the start of its period needs a ninth transition for bit 7, or the
stop bit starts one bit early.

## Signoff: the layer top (10 MHz)

`llm_layer.v` — the whole layer, seven projections, two attention heads, norm, RoPE, softmax and
SwiGLU — built with `build(until="bitstream")` at `clock_mhz` 10 on sky130A, `FP_CORE_UTIL` 30, no
macros, and these `asic` settings: `GRT_ANTENNA_REPAIR_JUMPER_ONLY` true, `DRT_ANTENNA_REPAIR_ITERS` 6
(without them the flow dies in antenna repair — see the ASIC section), and `EXTRA_EXCLUDED_CELLS` excluding
`sky130_fd_sc_hd__clkdlybuf*` (the eight cells `clkdlybuf4s15_{1,2}`, `clkdlybuf4s18_{1,2}`,
`clkdlybuf4s25_{1,2}`, `clkdlybuf4s50_{1,2}`; this build listed the eight names, and the glob
`sky130_fd_sc_hd__clkdlybuf*` is accepted and equivalent since ea1d0c8).

| | |
|---|---|
| Clock | 10 MHz (100 ns period), `clock_mhz` 10 |
| Die / core | 2357.44 x 2368.16 um (5.583 mm^2) / 5.501 mm^2 |
| Instances | 1,210,525: 276,528 standard cells (27,537 sequential, 55,724 timing-repair buffers of which 27,410 hold buffers, 2,500 antenna cells), 933,997 fill; 2.245 mm^2 of cell area, 40.8% utilization |
| Setup | met at all nine corners, worst **+4.114 ns at max_ss_100C_1v60** (TNS 0, 0 violations); +6.308 nom_ss, +8.308 min_ss, +52.057 max_tt, +53.245 nom_tt, +54.383 min_tt, +70.178 max_ff, +70.966 nom_ff, +71.720 min_ff. fmax_ss is about 10.4 MHz |
| Hold | met at all nine corners, worst **+0.0133 ns at max_ff_n40C_1v95** (TNS 0, 0 violations); +0.0378 nom_ff, +0.0598 min_ff, +0.1395 max_tt, +0.1784 nom_tt, +0.2136 min_tt, +0.5398 max_ss, +0.5978 nom_ss, +0.6510 min_ss |
| DRC | Magic 0, KLayout 0 (257 rules), router 0 |
| LVS | 0 errors, 0 unmatched devices, nets or pins; Netgen reports "Circuits match uniquely" |
| Antenna | 0 violating nets, 0 violating pins (2,500 antenna diodes); `manufacturability.antenna` Passed |
| XOR | 0 differences between the Magic and KLayout streamouts |
| Power | 23.15 mW at nom_tt_025C_1v80 (typical); 19.28 mW (min_ss) to 27.28 mW (max_ff) across the nine corners |
| Slew / cap / fanout | 51,423 / 776 / 748 violations, reported and not part of signoff |

`power__total` in `metrics.json` is the max_ff corner, 27.28 mW, not the typical figure: the 23.15 mW
above is nom_tt from `<sta-step>/nom_tt_025C_1v80/power.rpt`. Same rule as the pin-level design below.

This branch closes the 10 MHz timing the one-hot walker (8a8e0b2) left at -2.741 ns: setup moves to
+4.114 ns at max_ss (+6.86 ns) and hold stays met at +0.0133 ns. Before the walker (6d0d4b7) the same
layer closed at 5.548 mm^2 with ss WNS -13.67 ns, TNS -3.08 us over 768 endpoints; the 6-bit stream
index drove every read mux in k0/k1/v0/v1 (~18k loads), and the 128-bit one-hot walker (128 flops plus an
AND/OR tree; it assumes exactly 64 stream slots per head, slots 0..63 head 0 and 64..127 head 1, so a
stray extra request reads zero rather than X) moved the worst path onto the attention arithmetic.

Two changes carry the +6.86 ns gain, and the report should be read as their sum.

`fp_add.v` replaces the align add/sub and the rounding increment with Kogge-Stone prefix trees
(`fp_add_ks33`, `fp_add_inc25`) and takes `big` from the subtract carry-out, so the carry forms in
log2(width) levels. It is bit-exact: `check_fp_add` 2434 vectors, `check_llm_layer` 7857 cycles at
0.000e+00, and all fourteen checkers pass. The price is area: the three 33-bit trees (same-sign add,
aa-bb, bb-aa) cost 1,912 more cells and 14,704 um^2 at synthesis (134,852 vs 132,940 cells, 1.652 vs
1.637 mm^2). On the old max_ss path the 33-bit add/sub carry chain was 6.46 ns standalone and about
10.6 ns of the 56.06 ns routed `fp_add`; the rest of that path was launch/mux/opb 17.92 ns, `fp_mul`
25.71 ns (partial products + CSA tree + 48-bit add 15.18 ns, m24 mux 1.09 ns, round/ex/pack 9.44 ns),
the lane mux 1.16 ns, and the fp_add normalise/pack share.

The larger lever is a flow setting. OpenROAD's `RepairDesignPostGPL` had been using
`sky130_fd_sc_hd__clkdlybuf4s25_1` — a clock *delay* buffer — as its fanout buffer: 14,920 instances in
the previous final netlist, 31 of them on the old 108.6 ns path adding 35.46 ns, with output slews of
0.5-1.5 ns that also accounted for most of the 51,651 max-slew violations. Excluding the eight
`clkdlybuf*` cells makes the resizer choose `buf_1`/`clkbuf_4`/`buf_2` instead (28,010 buffers in 3,902
nets at repair; 55,724 timing-repair buffers total). The new worst path (`att_sel[55]` to
`u_head.u_score.l[7][26]`, the same attention-score path) is 94.10 ns of data delay with no clkdlybuf:
45 buffers of `buf_1`/`clkbuf_4`/`clkbuf_2`/`buf_2` (30.65 ns) and 88 logic cells (63.44 ns). Hold
repair uses `dlygate4sd3_1`, not clkdlybuf, in both runs (27,410 hold buffers vs 27,285 before), so
excluding clkdlybuf cost nothing for hold; the margin tightening (+0.0133 ns vs +0.0547 ns) is the
faster data paths, not the exclusion. Of the +6.86 ns setup gain, the buffer-cell change is the larger
share (35.46 ns of clkdlybuf delay on the old path against 30.65 ns of ordinary buffers on the new
one) and the adder the smaller (a ~10.6 ns carry-chain share of the old path, now six prefix levels).
The area story is not "more cells costs more area": cells rose from 271,251 to 276,528, but cell area
fell from 2.317 to 2.245 mm^2, because `buf_1` and `clkbuf_4` are much smaller than the delay cells
they replaced.

GDS `runs/run/final/gds/llm_layer.gds`, 374,429,964 bytes, sha256
`a6ea9d1c0acb0f4d210b62f20d3b1cc3e6405ac563c998b5a866c80676263a21`; read back from the file: top cell
`llm_layer`, 135 cells, 1 nm database unit, 2357.44 x 2368.16 um, 57,290,328 flattened shapes. As
before, place-and-route is deterministic but the GDS hash is not (BGNSTR timestamps differ between runs).

`shuttle_check` against `chipignite/user_project_wrapper` passes pdk, flow, gds, signoff (DRC, LVS,
antenna) and timing; it fails `die_size` (the check wants exactly the wrapper's 2920 x 3520 um box; this
die is 2357 x 2368 um, inside the slot's area but not its shape), `top_module` (the top is
`llm_layer`, not `user_project_wrapper`) and `io_pins` (308 top-level ports vs the slot's 38 pads).
This project is the layer core, not the slot wrapper; the Caravel shell and wishbone bridge are
`shuttle/user_project_wrapper.v` below.

## Signoff: the Caravel wrapper and wishbone bridge (10 MHz)

`shuttle/user_project_wrapper.v` is the standard Caravel user project top: wishbone slave
(`wb_clk_i`/`wb_rst_i`/`wbs_*`), 128-bit logic analyzer, `io_in`/`io_out`/`io_oeb[37:0]`, `analog_io[28:0]`,
`user_clock2`, `user_irq[2:0]`, and the optional power pins under `USE_POWER_PINS`. `shuttle/wishbone_bridge.v`
maps the layer through the 32-bit wishbone bus: x at 0x00, position 0's k at 0x20, v at 0x40, the attention and
ffn norms at 0x60 and 0x80, RoPE at 0xA0, scale at 0xC0, start at 0xC1, weight low/high/trigger at
0xC2/0xC3/0xC4 (a trigger write stalls until the engine's `w_ready`), status at 0xC5 and the 32 result
words at 0xE0..0xFF; the full map is in the file header. `matvec_block.v` and `llm_layer.v` now expose
`w_ready`. GPIO 0..7 show status (phase, done, row_req, w_ready, w_valid), GPIO 8..37 are inputs,
`user_irq[0]` is the sticky done interrupt, and the logic analyzer and analog pins are unused. The
design runs directly on `wb_clk_i`; a real chipIgnite project needs the management clock target set to
10 MHz (the default 40 MHz exceeds this layer's timing). The core stays at the 2357 x 2368 um box the
layer closed in (`CORE_AREA` `[5.52, 10.88, 2351.52, 2355.52]` inside `DIE_AREA` `[0, 0, 2920, 3520]`).

`tb/tb_shuttle.v` drives the wishbone port the way the management SoC does, streaming all seven weight
tensors; `check_shuttle.py` compares the 32 results with `L0.out` position 1 at **0.000e+00** over 2811
status polls, and `check_llm_layer.py` still passes 7857 cycles at 0.000e+00.

Built with `clock_mhz` 10, `CLOCK_PORT` `wb_clk_i`, `FP_SIZING` absolute, `DIE_AREA`, `CORE_AREA`,
`PL_RESIZER_HOLD_SLACK_MARGIN` 0.25 and the same antenna/clkdlybuf settings as the layer top.

| | |
|---|---|
| Clock | 10 MHz (100 ns period), `clock_mhz` 10 on `wb_clk_i` |
| Die / core | 2920.0 x 3520.0 um (10.278 mm^2) / 5.501 mm^2 (the layer's 2357 x 2368 um core box) |
| Cells | 288,577 standard cells (28,917 sequential), 2.374 mm^2 cell area, 43.2% of the core, 639 top-level ports (38 `io_*` pads) |
| Setup | met at all nine corners, worst **+3.425 ns at max_ss_100C_1v60** (TNS 0, 0 violations); +6.003 nom_ss, +8.506 min_ss, +51.053 max_tt, +52.552 nom_tt, +53.864 min_tt, +69.350 max_ff, +70.448 nom_ff, +71.327 min_ff |
| Hold | met at all nine corners, worst **+0.204 ns at max_ff_n40C_1v95** (TNS 0, 0 violations); +0.207 nom_ff, +0.215 min_ff, +0.517 max_tt, +0.525 nom_tt, +0.530 min_tt, +1.307 nom_ss, +1.291 min_ss, +1.316 max_ss |
| DRC | Magic 0, KLayout 0, router 0 |
| LVS | 0 errors, 0 net or device differences, 0 unmatched pins; Netgen "Circuits match uniquely"; `manufacturability.lvs` Passed |
| Antenna | 0 violating nets, 0 violating pins; `manufacturability.antenna` Passed |
| XOR | 0 differences between the Magic and KLayout streamouts |
| Power | 21.13 mW at nom_tt_025C_1v80 (typical: 15.93 mW internal, 5.20 mW switching, 3.55 uW leakage); 17.75 mW (min_ss) to 24.95 mW (max_ff) across the nine corners |
| Slew / cap / fanout | 56,396 / 959 / 929 violations, reported and not part of signoff |
| Disconnected pins | 352 unused interface bits (la_data_in/la_oenb 128 each, io_in 38, analog_io 29, unused wbs_adr_i 24, wbs_sel_i 4, user_clock2 1); reported, not a signoff failure |

GDS `runs/run/final/gds/user_project_wrapper.gds`, 387,664,948 bytes, sha256
`4ba8891a6a2205b3d0f9732bc7e6c7bb5af8cf95e8110449087b7ef1e258927a`; read back from the file: top cell
`user_project_wrapper`, 136 cells, 1 nm database unit, 2920.0 x 3520.0 um, 57,256,557 flattened shapes.

`shuttle_check` against `chipignite/user_project_wrapper` is **ready: true**: pdk, flow, gds, signoff
(DRC/LVS/antenna), timing, die_size, top_module and io_pins all pass; `io_pins` reads the final DEF and
counts 38 pads (`io_in/io_out/io_oeb[37:0]`), with the other 601 port bits connecting inside the Caravel
harness. `pad_ring_and_seal_ring` is not checked by kiln: the pad ring and seal ring come from the Caravel
harness, and ChipFoundry's `cf precheck` is the harness-side check.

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

1. Run the Caravel harness integration: `shuttle/user_project_wrapper.v` now has the standard port list,
   wishbone bridge and passes `shuttle_check` (`ready: true`, pad ring/seal ring not checked); the next
   step is the harness-side pad ring/seal ring and `cf precheck`, with the chipIgnite management clock
   target set to 10 MHz (default 40 MHz).
2. Q4_0 weights (Q8_0 only today), and a wider weight port or on-chip weight storage if tokens/s
   matters more than keeping Magic DRC / Netgen LVS in the flow.
3. The rest of the model: the token loop, the embedding table, position 0's k/v computed rather than
   supplied, and layers beyond layer 0. mini32 is 32-wide, one layer, two heads of 16; stories260K is
   64-wide, five layers, 8 query and 4 key-value heads, `n_ff` 172, F32 weights.
4. Optional: the normalise shifter is the largest single logic bucket in `fp_add` (19.5 ns routed);
   timing is met at 10 MHz (+4.114 ns) so it only matters for a faster clock. The 51,423 max-slew,
   776 max-cap and 748 max-fanout violations are reported but not signoff.
