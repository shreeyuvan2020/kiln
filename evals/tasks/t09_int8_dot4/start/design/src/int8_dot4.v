// TODO: implement. See the task description.
module int8_dot4 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire        [31:0] a,
    input  wire        [31:0] b,
    output reg                valid_out,
    output reg  signed [17:0] sum
);
    always @(posedge clk) begin valid_out <= 1'b0; sum <= 18'sd0; end
endmodule
