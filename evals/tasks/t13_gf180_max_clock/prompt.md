`design/src/mac8.v` is an 8-bit signed multiply-accumulate unit (`design/tb/tb.v` is its testbench). Find the fastest clock it can run at in the LibreLane classic flow on the open **gf180mcuD** process (GlobalFoundries 180 nm, the one used by the wafer.space shuttles; `--pdk gf180mcuD`, its default 7-track 5 V standard cell library; clock port `clk`, `FP_CORE_UTIL` 30, no constraints file) **without changing the RTL**.

Candidate clocks are whole numbers of MHz. Report in `design/result.json`:
- `max_clock_mhz`: the highest whole number of MHz at which the flow completes and meets timing (setup and hold, at every timing corner the flow analyses) and has no DRC violations
- `wns_ns`: the worst setup slack over all corners at that clock, in ns
- `die_area_um2`: the die area the flow reports at that clock

The claim is checked by re-running the flow at your clock, and one step faster, independently. The gf180mcuD PDK is installed under `~/.ciel` (LibreLane fetches it itself).
