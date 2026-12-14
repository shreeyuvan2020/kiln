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
module fp_mul (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    localparam [31:0] MAXF = 32'h7f7fffff;
    reg  [23:0] ma, mb;
    reg  signed [11:0] e;       // ea + eb - 127, signed: negative values must not reach the >= 255 test
    reg         sgn, z;

    // stage 1: decode
    always @(posedge clk) begin
        ma  <= {1'b1, a[22:0]};
        mb  <= {1'b1, b[22:0]};
        e   <= {2'b00, a[30:23]} + {2'b00, b[30:23]} - 12'sd127;
        sgn <= a[31] ^ b[31];
        z   <= (a[30:23] == 0) | (b[30:23] == 0);   // a subnormal input reads as zero (hwmath canon)
    end

    // stage 2: multiply and round, then write
    wire [47:0] p   = ma * mb;
    wire        top = p[47];
    wire [23:0] m24 = top ? p[47:24] : p[46:23];
    wire        grd = top ? p[23] : p[22];
    wire        sty = top ? (|p[22:0]) : (|p[21:0]);
    wire [24:0] qr  = {1'b0, m24} + (grd & (sty | m24[0]));   // round to nearest even, carry in qr[24]
    wire signed [12:0] ex = {e[11], e} + {12'd0, top} + {12'd0, qr[24]};
    wire [22:0] mf  = qr[22:0] & {23{~qr[24]}};               // a carry leaves a zero mantissa

    always @(posedge clk) begin
        if (z)
            y <= 32'd0;
        else if (ex < 0 || ex == 13'd0)
            y <= 32'd0;                                     // below 2^-126: flushed (before overflow)
        else if (ex >= 13'd255)
            y <= {sgn, MAXF[30:0]};                         // overflow: saturated
        else
            y <= {sgn, ex[7:0], mf};
    end
endmodule
