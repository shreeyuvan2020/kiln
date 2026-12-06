Implement `design/src/requant.v` (a stub with the right ports is there): the requantisation step of an int8 matrix-vector unit, which turns a 32-bit accumulator into an int8 output.

```
module requant (input clk, input signed [31:0] acc, input [15:0] mult, input [4:0] shift, output reg signed [7:0] q);
```
`q = saturate_int8( round( acc * mult / 2^shift ) )`, where
- `acc * mult` is computed exactly (it needs 48 bits),
- the division by 2^shift rounds to nearest, with ties rounded away from zero (so 1.5 -> 2 and -1.5 -> -2; for `shift = 0` there is no rounding),
- the result is clamped to the range -128..127.

It takes a new input every clock cycle (no stalls) and has a latency of exactly three cycles: inputs applied in cycle *n* (sampled at the clock edge that ends cycle *n*) show their result on `q` in cycle *n+3*. There is no reset and no valid signal. Cover the extremes: `acc = -2^31` and `2^31 - 1`, `mult = 65535`, `shift` from 0 to 31.

`design/tb/tb.v` is a small testbench. It is graded with a testbench that streams 522 vectors (hand-picked edge cases, dot products of Q8_0 blocks from a real model, and random ones), and by the physical flow: timing must be met with a 30 ns clock period (clock port `clk`) in the LibreLane classic flow on sky130A with `FP_CORE_UTIL` 30.
