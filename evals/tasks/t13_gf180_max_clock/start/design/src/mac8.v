module mac8 (
    input  wire               clk,
    input  wire               rst,
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    output reg  signed [23:0] acc
);
    always @(posedge clk) begin
        if (rst) acc <= 24'sd0;
        else     acc <= acc + a * b;
    end
endmodule
