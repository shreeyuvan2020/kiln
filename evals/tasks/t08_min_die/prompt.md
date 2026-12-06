`design/src/mac8.v` is an 8-bit signed multiply-accumulate unit (`design/tb/tb.v` is its testbench). Make the die as small as you can in the LibreLane classic flow on sky130A at a 50 MHz clock (20 ns, clock port `clk`, no constraints file) **without changing the RTL**, by choosing the core utilisation `FP_CORE_UTIL` (an integer percentage; higher means a smaller die). The flow must complete, with timing met at every corner and no DRC / LVS / antenna violations.

Report in `design/result.json`:
- `fp_core_util`: the highest integer `FP_CORE_UTIL` between 20 and 90 for which all that holds
- `die_area_um2`: the die area the flow reports at that utilisation

The claim is checked by re-running the flow at your utilisation, independently.
