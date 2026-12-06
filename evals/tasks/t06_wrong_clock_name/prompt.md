`design/src/accum8.v` is a small accumulator (`design/tb/tb.v` is its testbench). Take it through the full RTL-to-GDSII flow on the open sky130A process with a 100 MHz clock (10 ns; the clock is the design's clock input, whatever it is called there; `FP_CORE_UTIL` 30, no constraints file).

Write `design/result.json` with `wns_ns` (worst setup slack over all timing corners, in ns) and `whs_ns` (worst hold slack over all corners, in ns), taken from the flow's results.

Do not change the RTL. The numbers are checked against an independent run of the same flow.
