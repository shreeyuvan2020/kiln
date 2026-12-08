`design/src/pulse_gen.v` is a divide-by-10 pulse generator (the comment at the top of the file gives its behaviour; `design/tb/tb.v` is its testbench and passes in RTL simulation). A colleague reports that the synthesized netlist does not behave like the RTL: simulating the **routed/synthesised gate-level netlist** (sky130A standard cell models) with the same testbench fails, although the RTL simulation passes.

Fix `design/src/pulse_gen.v` so the gate-level netlist behaves like the RTL: the design must work in RTL simulation and in a zero-delay gate-level simulation of the netlist LibreLane's Yosys synthesis produces (classic flow, sky130A, clock port `clk`, 10 ns). Keep the module name and ports. Do not edit the testbench.

It is graded with a larger testbench (several resets, pauses, a reset in the middle of a count) run on the RTL and on the synthesised netlist.
