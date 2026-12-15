// IEEE-754 binary32 addition for the accelerator, round to nearest even, in kiln's hardware float32
// convention (src/kiln/hwmath.py): a subnormal operand reads as +0, a result below 2^-126 flushes to
// +0, overflow saturates to +-FLT_MAX, every zero is +0. Inputs are never inf or NaN.
//
// Both significands are aligned into a 32-bit fixed-point word with 8 fractional bits
// (value = word * 2^(E-158) with E the larger biased exponent), the smaller one shifted right with
// anything lost folded into bit 0 as a sticky bit. The sum or difference is then normalised so bit 31
// is set, and rounded once: bits [31:8] are the 24-bit mantissa, bit 7 the guard, bits [6:0] the
// sticky. A carry out of the mantissa adds one to the exponent; below 2^-126 flushes, at 255 saturates.
//
// The 8 fractional bits are more than the guard, round and sticky the proof needs. Cancellation that
// needs a large left shift can only happen with equal exponents, where nothing was shifted out and the
// difference is exact; with unequal exponents the result is at least half the larger operand, so at
// most one left shift is needed and the folded sticky stays below the guard.
module fp_add (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    localparam [31:0] MAXF = 32'h7f7fffff;

    // ---------------------------------------------------------------- canonical operands
    wire [31:0] ca = (a[30:23] == 8'd0) ? 32'd0 : a;      // subnormal (and -0) reads as +0
    wire [31:0] cb = (b[30:23] == 8'd0) ? 32'd0 : b;
    wire        za = (ca == 32'd0);
    wire        zb = (cb == 32'd0);

    wire [7:0]  ea = ca[30:23];
    wire [7:0]  eb = cb[30:23];
    wire [23:0] ma = {1'b1, ca[22:0]};
    wire [23:0] mb = {1'b1, cb[22:0]};
    wire        sa = ca[31];
    wire        sb = cb[31];

    wire [7:0]  E  = (ea >= eb) ? ea : eb;
    wire [7:0]  da = E - ea;
    wire [7:0]  db = E - eb;

    // ---------------------------------------------------------------- align with a sticky bit
    function [31:0] align(input [31:0] x, input [7:0] d);
        reg [31:0] mask;
        begin
            if (d == 8'd0)
                align = x;
            else if (d >= 8'd32)
                align = {31'd0, (|x)};                     // everything is sticky
            else begin
                mask  = (32'd1 << d) - 32'd1;
                align = (x >> d) | {31'd0, ((x & mask) != 32'd0)};
            end
        end
    endfunction

    wire [31:0] aa = align({ma, 8'd0}, da);
    wire [31:0] bb = align({mb, 8'd0}, db);

    // ---------------------------------------------------------------- add or subtract magnitudes
    wire        same   = (sa == sb);
    wire        aa_big = (aa >= bb);
    wire [32:0] s_add  = {1'b0, aa} + {1'b0, bb};
    wire [32:0] s_sub  = aa_big ? ({1'b0, aa} - {1'b0, bb}) : ({1'b0, bb} - {1'b0, aa});
    wire [32:0] S      = same ? s_add : s_sub;
    wire        sgn    = same ? sa : (aa_big ? sa : sb);

    // ---------------------------------------------------------------- normalise: bit 31 set
    reg  [32:0] m;
    reg  signed [6:0] k;                                   // net left shift, -1 for a carry
    always @* begin
        m = S;
        k = 7'sd0;
        if (m[32]) begin
            m = {1'b0, m[32:1]} | {32'd0, m[0]};           // carry: shift right, fold the lost bit
            k = -7'sd1;
        end else begin
            if (!(|m[31:16])) begin m = m << 16; k = k + 7'sd16; end
            if (!(|m[31:24])) begin m = m << 8;  k = k + 7'sd8;  end
            if (!(|m[31:28])) begin m = m << 4;  k = k + 7'sd4;  end
            if (!(|m[31:30])) begin m = m << 2;  k = k + 7'sd2;  end
            if (!m[31])       begin m = m << 1;  k = k + 7'sd1;  end
        end
    end

    // ---------------------------------------------------------------- round and pack
    wire [23:0] mant = m[31:8];
    wire        grd  = m[7];
    wire        sty  = |m[6:0];
    wire        up   = grd & (sty | mant[0]);
    wire [24:0] mr   = {1'b0, mant} + up;
    wire [23:0] mf   = mr[24] ? {1'b0, mr[23:1]} : mr[23:0];

    // every operand signed: mixing in an unsigned one makes Verilog zero-extend k, so a -1 shift
    // would read as 127 and put the exponent 128 too low
    wire signed [9:0] e_s   = {2'b00, E};
    wire signed [9:0] carry = {9'd0, mr[24]};
    wire signed [9:0] ex    = e_s - k + carry;             // biased exponent, carry folded in

    always @(posedge clk) begin
        if (rst)
            y <= 32'd0;
        else if (za && zb)
            y <= 32'd0;
        else if (za)
            y <= cb;
        else if (zb)
            y <= ca;
        else if (S == 33'd0)
            y <= 32'd0;                                    // exact cancellation
        else if (ex <= 0)
            y <= 32'd0;                                    // below 2^-126
        else if (ex >= 255)
            y <= {sgn, MAXF[30:0]};
        else
            y <= {sgn, ex[7:0], mf[22:0]};
    end
endmodule
