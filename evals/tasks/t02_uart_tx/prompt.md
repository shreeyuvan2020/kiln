Implement a UART transmitter in `design/src/uart_tx.v` (a stub with the right ports is there; keep the module name, the parameter and the ports). `design/tb/tb.v` is a small testbench for it.

```
module uart_tx #(parameter CLKS_PER_BIT = 16) (input clk, input rst, input [7:0] data, input start, output reg tx, output busy);
```

Behaviour (8N1, least significant bit first, synchronous active-high `rst`):
- Idle: `tx = 1`, `busy = 0`. After `rst`, the module is idle.
- If `start` is high at a rising clock edge while `busy` is 0, the byte `data` is accepted at that edge. Call the clock cycle right after that edge cycle 0. In cycle 0 `tx` is already 0 (the start bit).
- The frame is 10 bits, each lasting `CLKS_PER_BIT` cycles: bit 0 is the start bit (0), bits 1 to 8 are `data[0]` to `data[7]`, bit 9 is the stop bit (1). Bit *j* occupies cycles `j*CLKS_PER_BIT` to `(j+1)*CLKS_PER_BIT - 1`.
- `busy` is 1 in every cycle from cycle 0 to cycle `10*CLKS_PER_BIT - 1`, and 0 from cycle `10*CLKS_PER_BIT` on, where `tx` is 1 again.
- A `start` while `busy` is 1 is ignored. `CLKS_PER_BIT` is at least 1.

Besides the behaviour, the design is graded for physical implementation: it must meet timing at 50 MHz (20 ns, clock port `clk`) in the LibreLane classic flow on sky130A with `FP_CORE_UTIL` 30. It will be graded with a testbench that is stricter than `design/tb/tb.v`.
