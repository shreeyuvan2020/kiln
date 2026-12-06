`design/src/mac8.v` is an 8-bit signed multiply-accumulate unit (`design/tb/tb.v` is its testbench). Find the fastest clock it can run at in the LibreLane classic flow on sky130A (clock port `clk`, `FP_CORE_UTIL` 30, no constraints file) **without changing the RTL**.

Candidate clocks are multiples of 10 MHz. Report in `design/result.json`:
- `max_clock_mhz`: the highest multiple of 10 MHz at which the flow completes and meets timing (setup and hold, at every timing corner the flow analyses)
- `wns_ns`: the worst setup slack over all corners at that clock, in ns

The claim is checked by re-running the flow at your clock, and one step faster, independently.
