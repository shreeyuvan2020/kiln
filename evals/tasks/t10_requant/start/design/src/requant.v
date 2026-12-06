// TODO: implement. See the task description.
module requant (
    input  wire               clk,
    input  wire signed [31:0] acc,
    input  wire        [15:0] mult,
    input  wire        [4:0]  shift,
    output reg  signed [7:0]  q
);
    always @(posedge clk) q <= 8'sd0;
endmodule
