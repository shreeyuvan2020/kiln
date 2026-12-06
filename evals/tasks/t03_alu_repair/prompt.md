`design/src/alu.v` is a 16-bit ALU that does not work. `design/tb/tb.v` is its testbench (it prints PASS when everything is right).

Fix `design/src/alu.v` so that it compiles and behaves as the testbench expects. Keep the module name and the port list exactly as they are, and do not edit the testbench. The operations are selected by `op`: 0 add, 1 subtract, 2 and, 3 or, 4 xor, 5 shift left by `b[3:0]`, 6 logical shift right by `b[3:0]`, 7 signed less-than (`y` is 1 if `a < b` with both read as two's complement, else 0). Any other `op` gives 0. `zero` is high when `y` is 0.

It will be graded with a different, larger testbench.
