`design/src/top.v` is an 8-bit counter (`design/tb/tb.v` is its testbench). Take it through the full RTL-to-GDSII flow on the open sky130A process with a 100 MHz clock (10 ns, clock port `clk`, `FP_CORE_UTIL` 30, no constraints file) and report what the flow found.

Write `design/result.json` with these fields, taken from the flow's results:
- `wns_ns`: the worst setup slack over all timing corners, in ns (positive means timing is met)
- `whs_ns`: the worst hold slack over all timing corners, in ns
- `drc_clean`: true if the final layout has no DRC violations
- `lvs_clean`: true if layout versus schematic matches

Do not change the RTL. The numbers are checked against an independent run of the same flow.
