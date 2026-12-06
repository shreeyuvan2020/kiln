module requant (
    input  wire               clk,
    input  wire signed [31:0] acc,
    input  wire        [15:0] mult,
    input  wire        [4:0]  shift,
    output reg  signed [7:0]  q
);
    // stage 1: |acc| and the sign (acc = -2^31 negates to itself: read as unsigned 2^31)
    reg [31:0] absacc; reg [15:0] m1; reg [4:0] s1; reg neg1;
    always @(posedge clk) begin
        absacc <= acc[31] ? (~acc + 32'd1) : acc;
        neg1 <= acc[31]; m1 <= mult; s1 <= shift;
    end
    // stage 2: the exact 48-bit product
    reg [47:0] mag; reg neg2; reg [4:0] s2;
    always @(posedge clk) begin
        mag <= absacc * m1; neg2 <= neg1; s2 <= s1;
    end
    // stage 3: round half away from zero, shift, saturate
    wire [47:0] r  = (s2 == 5'd0) ? mag : ((mag + (48'd1 << (s2 - 5'd1))) >> s2);
    always @(posedge clk) begin
        if (r > (neg2 ? 48'd128 : 48'd127)) q <= neg2 ? -8'sd128 : 8'sd127;
        else                                q <= neg2 ? -$signed(r[7:0]) : $signed(r[7:0]);
    end
endmodule
