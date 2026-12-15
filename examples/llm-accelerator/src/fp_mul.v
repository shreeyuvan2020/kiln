// IEEE-754 binary32 multiplication, round to nearest even, with kiln's hardware float32 conventions
// (hwmath.py): subnormal operands read as zero, a result below 2^-126 is +0, overflow saturates to
// +-FLT_MAX, every zero is +0. Inputs are never inf or NaN.
//
// Two cycles: decode, then multiply and round.
//
// Rounding (p = ma*mb in [2^46, 2^48)): the 24-bit mantissa is p[47:24] when p[47] is set (value in
// [2,4), exponent e+1) and p[46:23] otherwise (value in [1,2), exponent e); the guard is the next bit
// and the sticky is the rest. A carry out of the rounded mantissa (qr[24]) bumps the exponent and
// leaves a zero mantissa. Underflow is tested before overflow: a result below 2^-126 is flushed to
// zero whatever its size, and a negative exponent must not reach the unsigned >= 255 overflow test.
// Combinational core: the same arithmetic as the second stage of fp_mul, without the pipeline
// registers, so a control FSM can sequence one operation per cycle (rmsnorm.v).
module fp_mul_core (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] y
);
    localparam [31:0] MAXF = 32'h7f7fffff;
    wire [23:0] ma = {1'b1, a[22:0]};
    wire [23:0] mb = {1'b1, b[22:0]};
    wire signed [11:0] e = {2'b00, a[30:23]} + {2'b00, b[30:23]} - 12'sd127;
    wire sgn = a[31] ^ b[31];
    wire z   = (a[30:23] == 0) | (b[30:23] == 0);   // a subnormal input reads as zero (hwmath canon)

    wire [47:0] p   = ma * mb;
    wire        top = p[47];
    wire [23:0] m24 = top ? p[47:24] : p[46:23];
    wire        grd = top ? p[23] : p[22];
    wire        sty = top ? (|p[22:0]) : (|p[21:0]);
    wire [24:0] qr  = {1'b0, m24} + (grd & (sty | m24[0]));   // round to nearest even, carry in qr[24]
    wire signed [12:0] ex = {e[11], e} + {12'd0, top} + {12'd0, qr[24]};
    wire [22:0] mf  = qr[22:0] & {23{~qr[24]}};               // a carry leaves a zero mantissa

    assign y = z              ? 32'd0
             : (ex <= 13'sd0) ? 32'd0                         // below 2^-126: flushed (before overflow)
             : (ex >= 13'd255) ? {sgn, MAXF[30:0]}            // overflow: saturated
             : {sgn, ex[7:0], mf};
endmodule

module fp_mul (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    // stage 1: decode (register the operands), stage 2: multiply and round, then write
    reg [31:0] ar, br;
    wire [31:0] cy;
    fp_mul_core u_core (.a(ar), .b(br), .y(cy));
    always @(posedge clk) begin
        ar <= a;
        br <= b;
        y  <= cy;
    end
endmodule
