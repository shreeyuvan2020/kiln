Implement `design/src/weight_tile.v` (a stub with the right ports is there): a 1 KB on-chip weight buffer for a quantised matrix-vector unit, built on **one** OpenRAM macro of the sky130A PDK, `sky130_sram_1kbyte_1rw1r_32x256_8` (256 words of 32 bits; its Verilog model is `libs.ref/sky130_sram_macros/verilog/sky130_sram_1kbyte_1rw1r_32x256_8.v` in the PDK, which is under `~/.ciel` unless `PDK_ROOT` says otherwise).

```
module weight_tile (input clk, input wr_en, input [7:0] wr_addr, input [31:0] wr_data,
                    input rd_en, input [7:0] rd_addr, output reg [31:0] rd_data, output reg rd_valid);
```
- Write: when `wr_en` is high at a clock edge, `wr_data` is stored at `wr_addr` (all four bytes).
- Read: when `rd_en` is high at a clock edge, the word at `rd_addr` appears on `rd_data` with `rd_valid = 1` exactly **two** cycles after the edge that sampled the request (a read applied in cycle *n* shows in cycle *n+2*); `rd_valid` is 0 in every other cycle. A read and a write of the same cycle never target the same address. Reads can be issued every cycle.
- Reads must use the macro's read-only port 1 (`clk1`, `csb1`, `addr1`, `dout1`) and writes its port 0, so a read never blocks a write. Port 0's `csb0`/`web0` must keep the macro idle when `wr_en` is low (the macro's chip-select and write-enable are active **low**).
- The macro's `dout1` is only valid after the **falling** edge following the request, and is not held: capture it into a register in time.

`design/tb/tb.v` is a small testbench (it instantiates the real macro model through your module; compile it together with the macro's Verilog model). It will be graded with a larger testbench with back-to-back reads and interleaved writes, and by the physical flow with the macro placed: LibreLane classic flow on sky130A at **50 MHz** (20 ns, clock port `clk`), the macro instance named `u_ram`, placed at (60, 60) in a die of 700 x 700 um (the grader supplies the macro configuration, the die and the 0.04 ns → 0.5 ns slew relaxation of the OpenRAM library). Setup and hold must be met at every corner it analyses, with routing DRC clean. (the flow stops after KLayout's stream-out and render, as Magic cannot read the macro's GDS: no Magic/KLayout DRC or LVS.)
