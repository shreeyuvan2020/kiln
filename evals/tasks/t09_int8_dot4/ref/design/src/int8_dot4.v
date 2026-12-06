module int8_dot4 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire        [31:0] a,
    input  wire        [31:0] b,
    output reg                valid_out,
    output reg  signed [17:0] sum
);
    reg               v1;
    reg signed [15:0] p0, p1, p2, p3;
    always @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; valid_out <= 1'b0; sum <= 18'sd0;
            p0 <= 16'sd0; p1 <= 16'sd0; p2 <= 16'sd0; p3 <= 16'sd0;
        end else begin
            v1 <= valid_in;
            p0 <= $signed(a[7:0])   * $signed(b[7:0]);
            p1 <= $signed(a[15:8])  * $signed(b[15:8]);
            p2 <= $signed(a[23:16]) * $signed(b[23:16]);
            p3 <= $signed(a[31:24]) * $signed(b[31:24]);
            valid_out <= v1;
            sum <= p0 + p1 + p2 + p3;
        end
    end
endmodule
