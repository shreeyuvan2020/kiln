// Icepi Zero (ECP5-25F, CABGA256) top for the UART host interface.
//
// The board has a 50 MHz oscillator on M1, an FTDI FT231X on usb_rx (K16, from the FTDI's TX) and
// usb_tx (K15, to the FTDI's RX), button[0] on C4 with a pull-up (pressed reads 0), and five LEDs.
// The accelerator closes at 35.9 MHz on ECP5, so the top runs on a 25 MHz PLL output: 217 clocks per
// bit is 115200 baud at 25 MHz. led0 shows `done` (a result has come back) and led1..led4 show the
// low four bits of the last result.
module icepi_top #(
    parameter integer CLKS_PER_BIT = 217
) (
    input  wire clk,
    input  wire btn_n,
    input  wire usb_rx,
    output wire usb_tx,
    output wire led0,
    output wire led1,
    output wire led2,
    output wire led3,
    output wire led4
);
    wire clk25;
    wire locked;
`ifdef SYNTHESIS
    pll25 u_pll (.clk(clk), .clk25(clk25), .locked(locked));
`else
    assign clk25 = clk;                 // simulation drives the clock directly and overrides CLKS_PER_BIT
    assign locked = 1'b1;
`endif
    wire rst = ~btn_n | ~locked;
    wire [31:0] y;
    wire done;

    uart_top #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_uart (
        .clk(clk25), .rst(rst), .rxd(usb_rx), .txd(usb_tx), .y(y), .done(done));

    assign led0 = done;
    assign led1 = y[0];
    assign led2 = y[1];
    assign led3 = y[2];
    assign led4 = y[3];
endmodule
