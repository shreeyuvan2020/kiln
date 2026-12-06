module mac16 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire signed [15:0] a,
    input  wire signed [15:0] b,
    output reg  signed [39:0] acc
);
    // stage 0: register the inputs (the input delay leaves no time for a multiplier); stage 1: a * b as two narrower products;
    // stage 2: add them; stage 3: accumulate
    reg signed [15:0] a0, b0; reg v0;
    reg signed [24:0] p_lo; reg signed [23:0] p_hi; reg v1;
    reg signed [31:0] prod; reg v2;
    always @(posedge clk) begin
        if (rst) begin
            a0 <= 0; b0 <= 0; v0 <= 1'b0; p_lo <= 0; p_hi <= 0; v1 <= 1'b0; prod <= 0; v2 <= 1'b0; acc <= 40'sd0;
        end else begin
            a0 <= a; b0 <= b; v0 <= valid_in;
            p_lo <= a0 * $signed({1'b0, b0[7:0]});
            p_hi <= a0 * $signed(b0[15:8]);
            v1   <= v0;
            prod <= p_lo + (p_hi <<< 8);
            v2   <= v1;
            if (v2) acc <= acc + prod;
        end
    end
endmodule
