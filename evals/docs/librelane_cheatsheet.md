# LibreLane cheat sheet (condition C only)

Run the classic RTL-to-GDSII flow from a directory that holds `config.json`:

    librelane config.json --pdk sky130A --run-tag t1 --overwrite --hide-progress-bar

Minimal `config.json`:

    {"DESIGN_NAME": "top", "VERILOG_FILES": ["/abs/path/top.v"], "CLOCK_PORT": "clk", "CLOCK_PERIOD": 10, "FP_CORE_UTIL": 30}

- `CLOCK_PERIOD` is in ns. `CLOCK_PORT` must be the name of the clock input of the top module; with the wrong name the flow
  finishes but the timing numbers are meaningless (a slack around 1e42 means "no paths found").
- Output: `runs/<tag>/final/metrics.json` (flat keys) and `runs/<tag>/<NN>-<step>/` with logs and reports.
  Setup slack: `timing__setup__ws` (worst over corners; `...__ws__corner:<corner>` per corner), hold `timing__hold__ws`,
  violation counts `timing__setup_vio__count` / `timing__hold_vio__count`, die area `design__die__area`,
  DRC `magic__drc_error__count` and `route__drc_errors`, LVS `design__lvs_error__count`, antenna `antenna__violating__nets`.
- `--to <StepId>` stops early, e.g. `--to Yosys.Synthesis` (the metric `design__inferred_latch__count` counts latches).
- A setup/hold violation makes librelane exit non-zero after the whole flow; the run directory is still complete.
- Placement can fail on a small die (`[DPL-0036]`); lower `FP_CORE_UTIL`.
- Simulation: `iverilog -g2012 -o sim.vvp design.v tb.v && vvp sim.vvp`.
