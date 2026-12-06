Implement `design/src/int8_dot4.v` (a stub with the right ports is there): a pipelined dot product of two vectors of four signed 8-bit integers, the core of a quantised (Q8_0) matrix-vector unit.

```
module int8_dot4 (input clk, input rst, input valid_in, input [31:0] a, input [31:0] b,
                  output reg valid_out, output reg signed [17:0] sum);
```
- `a` and `b` each hold four signed 8-bit integers, element 0 in the low byte (`a[7:0]`), element 3 in `a[31:24]`.
- `sum` is the exact dot product: `a0*b0 + a1*b1 + a2*b2 + a3*b3` as a signed number (it needs all 18 bits: four times -128 * -128 is 65536).
- It accepts one operand pair per clock cycle (`valid_in` high), with no stalls. Operands applied with `valid_in` low are ignored.
- Latency is exactly two cycles: operands applied in cycle *n* (sampled at the clock edge that ends cycle *n*) give `valid_out = 1` and the result on `sum` in cycle *n+2*. `valid_out` is 0 in every other cycle. `sum` is a don't-care when `valid_out` is 0.
- `rst` is synchronous, active high, and clears `valid_out` and anything in flight.

`design/tb/tb.v` is a small testbench. It will be graded with a large testbench that streams int8 values taken from a real model, with gaps and back-to-back, and by the physical flow: timing must be met at 50 MHz (20 ns, clock port `clk`) in the LibreLane classic flow on sky130A with `FP_CORE_UTIL` 30.
