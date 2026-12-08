`design/src/mac16.v` is a 16x16 multiply-accumulate unit: while `valid_in` is high, `acc` adds `a * b` (signed) at each clock edge; `rst` (synchronous) clears `acc`. `design/tb/tb.v` is a small testbench for it.

It is too slow: the target is a 60 MHz clock (period 1000/60 = 16.67 ns, clock port `clk`) in the LibreLane classic flow on sky130A with `FP_CORE_UTIL` 30, and timing is not met. Change `design/src/mac16.v` so that timing is met at 60 MHz.

You may add pipeline stages. Keep the module name and ports. After the last valid input, `acc` must show the complete sum within 5 clock cycles. `rst` must clear `acc` at the clock edge where it is sampled high, exactly as in the original (so `acc` is 0 right after that edge); anything still in the pipeline at that moment is dropped. Samples applied while `valid_in` is low must not be accumulated. Do not edit the testbench.

It will be graded with a larger testbench and by running the flow.
