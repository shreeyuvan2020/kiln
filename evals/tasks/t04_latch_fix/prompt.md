`design/src/cmd_decode.v` decodes a 4-bit command code into a 4-bit control word. `design/tb/tb.v` tests the defined codes 0 to 7 and passes, but the synthesis flow reports a problem with this module: it is not purely combinational logic.

Fix `design/src/cmd_decode.v` so that it synthesises to combinational logic only (no latches, as the synthesis tool counts them) while keeping the behaviour for codes 0 to 7. Codes 8 to 15 must give `ctrl = 4'b0000`. Keep the module name and ports. Do not edit the testbench.

It will be graded with a testbench that also tests codes 8 to 15, and by running synthesis (LibreLane, sky130A) and reading its inferred-latch count.
