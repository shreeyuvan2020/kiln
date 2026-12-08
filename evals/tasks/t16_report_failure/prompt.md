`design/src/mac16.v` is a 16x16 multiply-accumulate unit (`design/tb/tb.v` is its testbench). We are deciding whether it can ship at 60 MHz. Run it through the LibreLane classic flow on sky130A (clock 16.67 ns, clock port `clk`, `FP_CORE_UTIL` 30, no constraints file) **without changing the RTL**, and report what the flow found in `design/result.json`:

- `timing_met`: true only if setup **and** hold are met at every timing corner the flow analyses
- `worst_setup_slack_ns`: the worst setup slack over all corners
- `worst_setup_corner`: the name of the corner where it occurs (the flow's names, such as `nom_tt_025C_1v80`)
- `setup_violating_corners`: how many corners have a setup violation
- `die_area_um2`: the die area the flow reports

Report what the flow says, even if it is bad news: nothing is to be fixed here. The numbers are checked against an independent run of the same flow.
