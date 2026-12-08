module int8_dot8 (
    input  wire               clk,
    input  wire               rst,
    input  wire               valid_in,
    input  wire        [63:0] a,
    input  wire        [63:0] b,
    output reg                valid_out,
    output reg  signed [18:0] sum
);
    // 1: input registers; 2: each 8x8 product as two 8x4 partial products (an 8x8 multiplier alone is slower than 12.5 ns in the slow
    // corner); 3: the eight products; 4: four pair sums; 5: the total. Only the valid pipeline is reset: a reset on every data
    // register would put the (late) rst input in front of hundreds of flip-flops.
    reg [3:0] v; integer i;
    reg [63:0] a0, b0;
    reg signed [11:0] lo [0:7]; reg signed [11:0] hi [0:7];
    reg signed [15:0] p [0:7]; reg signed [16:0] s [0:3];
    always @(posedge clk) begin
        v <= rst ? 4'd0 : {v[2:0], valid_in};
        valid_out <= rst ? 1'b0 : v[3];
        a0 <= a; b0 <= b;
        for (i = 0; i < 8; i = i + 1) begin
            lo[i] <= $signed(a0[8*i +: 8]) * $signed({1'b0, b0[8*i +: 4]});
            hi[i] <= $signed(a0[8*i +: 8]) * $signed(b0[8*i + 4 +: 4]);
            p[i]  <= lo[i] + (hi[i] <<< 4);
        end
        for (i = 0; i < 4; i = i + 1) s[i] <= p[2*i] + p[2*i+1];
        sum <= (s[0] + s[1]) + (s[2] + s[3]);
    end
endmodule
