// TODO: implement. See the task description for the behaviour.
module uart_tx #(parameter CLKS_PER_BIT = 16) (
    input        clk,
    input        rst,
    input  [7:0] data,
    input        start,
    output reg   tx,
    output       busy
);
    initial tx = 1'b1;
    assign busy = 1'b0;
endmodule
