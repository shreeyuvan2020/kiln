`design/src/int8_dot8.v` is a dot product of two vectors of eight signed 8-bit integers (element *i* in bits `8*i +: 8` of `a` and `b`), the inner step of an int8 matrix-vector unit:

```
module int8_dot8 (input clk, input rst, input valid_in, input [63:0] a, input [63:0] b,
                  output reg valid_out, output reg signed [18:0] sum);
```
`sum` is the exact dot product (19 bits: eight times -128 * -128 is 131072 -> needs 19 bits signed). One operand pair is accepted per clock cycle (`valid_in` high) with no stalls; operands applied while `valid_in` is low are ignored. Latency is exactly **five** cycles: operands applied in cycle *n* (sampled at the clock edge that ends cycle *n*) give `valid_out = 1` and the result on `sum` in cycle *n+5*; `valid_out` is 0 in every other cycle, and `sum` is a don't-care when `valid_out` is 0. `rst` is synchronous, active high, and clears `valid_out` and anything in flight (the `valid_out` pipeline must be flushed; the data path need not be).

The file in `design/src/` is functionally right (`design/tb/tb.v` passes) but computes everything between two registers and does **not** meet timing. Restructure it, keeping the module name, ports and the five-cycle latency, so that the LibreLane classic flow on sky130A (clock port `clk`, `FP_CORE_UTIL` 30, no constraints file) meets timing at **80 MHz** (12.5 ns): setup and hold at every corner it analyses. Do not edit the testbench.

It is graded with a testbench that streams 485 operand pairs from a real model's Q8_0 tensors (with gaps, back to back, and a reset in the middle), and by running the flow.
