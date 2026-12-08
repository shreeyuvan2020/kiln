// A straightforward implementation: correct, but it does not meet 80 MHz. See the task description.
module int8_dot8 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire        [63:0] a,
    input  wire        [63:0] b,
    output reg                valid_out,
    output reg  signed [18:0] sum
);
    reg [3:0] v;
    reg signed [18:0] s;
    integer i;
    always @* begin
        s = 0;
        for (i = 0; i < 8; i = i + 1) s = s + $signed(a[8*i +: 8]) * $signed(b[8*i +: 8]);
    end
    reg signed [18:0] d1, d2, d3, d4;
    always @(posedge clk) begin
        if (rst) begin v <= 4'd0; valid_out <= 1'b0; sum <= 19'sd0; d1 <= 0; d2 <= 0; d3 <= 0; d4 <= 0; end
        else begin
            v <= {v[2:0], valid_in}; valid_out <= v[3];
            d1 <= s; d2 <= d1; d3 <= d2; d4 <= d3; sum <= d4;
        end
    end
endmodule
