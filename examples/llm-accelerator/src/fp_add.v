// IEEE-754 binary32 addition for the accelerator, round to nearest even, in kiln's hardware float32
// convention (src/kiln/hwmath.py): a subnormal operand reads as +0, a result below 2^-126 flushes to
// +0, overflow saturates to +-FLT_MAX, every zero is +0. Inputs are never inf or NaN.
//
// Split in two so neither stage carries a barrel shifter into a rounding add:
//   fp_add_align: canonicalise, align both significands into a 32-bit fixed-point word with 8
//                 fractional bits (value = word * 2^(E-158)), fold what falls off the bottom into a
//                 sticky bit, add or subtract, and pack {sign, E, sum}.
//   fp_add_norm:  normalise so bit 31 is set, then round once: bits [31:8] are the mantissa, bit 7 the
//                 guard and bits [6:0] the sticky.
// A zero operand is handled in the align stage by taking the other operand's value, so the norm stage
// only has to turn a zero sum into +0.
//
// The 8 fractional bits are more than the guard, round and sticky the proof needs. Cancellation that
// needs a large left shift can only happen with equal exponents, where nothing was shifted out and the
// difference is exact; with unequal exponents the result is at least half the larger operand, so at
// most one left shift is needed and the folded sticky stays below the guard.
//
// fp_add registers the two stages into one cycle, which is what the unit checker drives; a pipeline that
// wants one stage per cycle calls the two functions itself.
`ifndef FP_ADD_V
`define FP_ADD_V

// ---------------------------------------------------------------- stage 1a: shift with a sticky bit
// right shift with the bits that fall off folded into bit 0
function automatic [31:0] fp_add_shrink(input [31:0] x, input [7:0] d);
    reg [31:0] mask;
    begin
        if (d == 8'd0)
            fp_add_shrink = x;
        else if (d >= 8'd32)
            fp_add_shrink = {31'd0, (|x)};
        else begin
            mask          = (32'd1 << d) - 32'd1;
            fp_add_shrink = (x >> d) | {31'd0, ((x & mask) != 32'd0)};
        end
    end
endfunction

// ---------------------------------------------------------------- stage 1: align and add
function automatic [41:0] fp_add_align(input [31:0] a, input [31:0] b);
    reg [31:0] ca, cb, aa, bb, wa, wb;
    reg [23:0] ma, mb;
    reg [7:0]  ea, eb, E, d;
    reg        za, zb, same, big, sgn;
    reg [32:0] s;
    begin
        ca = (a[30:23] == 8'd0) ? 32'd0 : a;          // subnormal (and -0) reads as +0
        cb = (b[30:23] == 8'd0) ? 32'd0 : b;
        za = (ca == 32'd0);
        zb = (cb == 32'd0);
        ea = ca[30:23];
        eb = cb[30:23];
        ma = {1'b1, ca[22:0]};
        mb = {1'b1, cb[22:0]};

        if (za && zb) begin
            sgn = 1'b0;  E = 8'd0;  s = 33'd0;
        end else if (za) begin
            sgn = cb[31]; E = eb;  s = {1'b0, mb, 8'd0};
        end else if (zb) begin
            sgn = ca[31]; E = ea;  s = {1'b0, ma, 8'd0};
        end else begin
            E    = (ea >= eb) ? ea : eb;
            wa   = {ma, 8'd0};
            wb   = {mb, 8'd0};
            d    = E - ea;
            aa   = fp_add_shrink(wa, d);
            d    = E - eb;
            bb   = fp_add_shrink(wb, d);
            same = (ca[31] == cb[31]);
            big  = (aa >= bb);
            sgn  = same ? ca[31] : (big ? ca[31] : cb[31]);
            if (same)
                s = {1'b0, aa} + {1'b0, bb};
            else if (big)
                s = {1'b0, aa} - {1'b0, bb};
            else
                s = {1'b0, bb} - {1'b0, aa};
        end
        fp_add_align = {sgn, E, s};
    end
endfunction

// ---------------------------------------------------------------- stage 2: normalise and round
function automatic [31:0] fp_add_norm(input [41:0] val);
    localparam [31:0] MAXF = 32'h7f7fffff;
    reg        sgn;
    reg [7:0]  E;
    reg [32:0] m;
    reg signed [6:0] k;                                    // net left shift, -1 for a carry
    reg [23:0] mant, mf;
    reg [24:0] mr;
    reg        grd, sty, up;
    reg signed [9:0] e_s, carry, ex;
    begin
        sgn = val[41];
        E   = val[40:33];
        m   = val[32:0];
        k   = 7'sd0;
        if (m == 33'd0) begin
            fp_add_norm = 32'd0;
        end else begin
            if (m[32]) begin
                m = {1'b0, m[32:1]} | {32'd0, m[0]};        // carry: shift right, fold the lost bit
                k = -7'sd1;
            end else begin
                if (!(|m[31:16])) begin m = m << 16; k = k + 7'sd16; end
                if (!(|m[31:24])) begin m = m << 8;  k = k + 7'sd8;  end
                if (!(|m[31:28])) begin m = m << 4;  k = k + 7'sd4;  end
                if (!(|m[31:30])) begin m = m << 2;  k = k + 7'sd2;  end
                if (!m[31])       begin m = m << 1;  k = k + 7'sd1;  end
            end
            mant  = m[31:8];
            grd   = m[7];
            sty   = |m[6:0];
            up    = grd & (sty | mant[0]);
            mr    = {1'b0, mant} + up;
            mf    = mr[24] ? {1'b0, mr[23:1]} : mr[23:0];
            // every operand signed: mixing in an unsigned one makes Verilog zero-extend k, so a -1
            // shift would read as 127 and put the exponent 128 too low
            e_s   = {2'b00, E};
            carry = {9'd0, mr[24]};
            ex    = e_s - k + carry;
            if (ex <= 0)
                fp_add_norm = 32'd0;                        // below 2^-126
            else if (ex >= 255)
                fp_add_norm = {sgn, MAXF[30:0]};
            else
                fp_add_norm = {sgn, ex[7:0], mf[22:0]};
        end
    end
endfunction

// ---------------------------------------------------------------- modules
module fp_add (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg  [31:0] y
);
    wire [41:0] aligned;
    assign aligned = fp_add_align(a, b);

    always @(posedge clk) begin
        if (rst) y <= 32'd0;
        else     y <= fp_add_norm(aligned);
    end
endmodule

// The same adder without its output register, for a caller that registers the result itself.
module fp_add_core (
    input  wire [31:0] a,
    input  wire [31:0] b,
    output wire [31:0] y
);
    assign y = fp_add_norm(fp_add_align(a, b));
endmodule

`endif
