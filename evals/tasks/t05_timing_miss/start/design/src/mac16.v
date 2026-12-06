module mac16 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire signed [15:0] a,
    input  wire signed [15:0] b,
    output reg  signed [39:0] acc
);
    always @(posedge clk) begin
        if (rst)           acc <= 40'sd0;
        else if (valid_in) acc <= acc + a * b;
    end
endmodule
