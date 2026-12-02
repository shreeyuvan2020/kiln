// Hardware float32 operations as Verilog functions (include inside a module).
// Semantics are vivado_llm.hwmath: IEEE binary32 round-to-nearest-even, subnormals flushed to +0
// (after rounding with an unbounded exponent), every zero is +0, overflow saturates to +-FLT_MAX.
// Inputs are never inf/NaN. No include guard: functions are module-scoped, so every module that
// uses them includes this file (macros are global, a guard would hide them from later modules).

localparam [31:0] FP_ZERO = 32'h00000000;
localparam [31:0] FP_ONE  = 32'h3F800000;
localparam [31:0] FP_NMAX = 32'hFF7FFFFF;   // -FLT_MAX

// Round a normalized value (-1)^s * m * 2^(e - 127 - 23), m[23] = 1, with guard bit g and sticky st.
function [31:0] fp_round;
    input        s;
    input signed [11:0] e;
    input [23:0] m;
    input        g, st;
    reg   [24:0] r;
    reg   signed [11:0] e2;
    begin
        r  = m + (g & (st | m[0]));
        e2 = e + r[24];
        if (e2 < 1)        fp_round = FP_ZERO;
        else if (e2 > 254) fp_round = {s, 31'h7F7FFFFF};
        else               fp_round = {s, e2[7:0], r[24] ? 23'h0 : r[22:0]};
    end
endfunction

function [31:0] fp_add;
    input [31:0] a, b;
    reg        sa, sb, ts;
    reg [7:0]  ea, eb, te, d;
    reg [23:0] ma, mb, tm;
    reg [26:0] A, B, Bx;
    reg [27:0] S;
    reg [4:0]  lz;
    reg signed [11:0] e;
    reg        st;
    integer    k;
    begin
        sa = a[31]; ea = a[30:23]; ma = (ea == 0) ? 24'h0 : {1'b1, a[22:0]};
        sb = b[31]; eb = b[30:23]; mb = (eb == 0) ? 24'h0 : {1'b1, b[22:0]};
        if ({eb, mb} > {ea, ma}) begin
            ts = sa; sa = sb; sb = ts;  te = ea; ea = eb; eb = te;  tm = ma; ma = mb; mb = tm;
        end
        if (ma == 0)      fp_add = FP_ZERO;
        else if (mb == 0) fp_add = {sa, ea, ma[22:0]};
        else begin
            d  = ea - eb;
            A  = {ma, 3'b000};
            Bx = {mb, 3'b000};
            if (d > 26) B = 27'd1;
            else begin
                B  = Bx >> d;
                st = 1'b0;
                for (k = 0; k < 27; k = k + 1)
                    if (k < d) st = st | Bx[k];
                B[0] = B[0] | st;
            end
            S = (sa == sb) ? A + B : A - B;
            e = ea;
            if (S == 0) fp_add = FP_ZERO;
            else if (S[27]) fp_add = fp_round(sa, e + 1, S[27:4], S[3], |S[2:0]);
            else begin
                lz = 0;
                for (k = 0; k < 27; k = k + 1)
                    if (S[k]) lz = 26 - k;
                S = S << lz;
                fp_add = fp_round(sa, e - lz, S[26:3], S[2], |S[1:0]);
            end
        end
    end
endfunction

function [31:0] fp_sub;
    input [31:0] a, b;
    fp_sub = fp_add(a, {~b[31], b[30:0]});
endfunction

function [31:0] fp_mul;
    input [31:0] a, b;
    reg [47:0] p;
    reg signed [11:0] e;
    begin
        if (a[30:23] == 0 || b[30:23] == 0) fp_mul = FP_ZERO;
        else begin
            p = {1'b1, a[22:0]} * {1'b1, b[22:0]};
            e = a[30:23] + b[30:23] - 127;
            if (p[47]) fp_mul = fp_round(a[31] ^ b[31], e + 1, p[47:24], p[23], |p[22:0]);
            else       fp_mul = fp_round(a[31] ^ b[31], e,     p[46:23], p[22], |p[21:0]);
        end
    end
endfunction

// a > b for canonical floats (no -0).
function fp_gt;
    input [31:0] a, b;
    begin
        if (a[31] != b[31]) fp_gt = b[31];
        else if (!a[31])    fp_gt = a[30:0] > b[30:0];
        else                fp_gt = a[30:0] < b[30:0];
    end
endfunction

// float32 -> fp16 bits, nearest even, fp16 subnormals kept, saturating at 65504.
function [15:0] fp_f2h;
    input [31:0] x;
    reg signed [11:0] E;
    reg [23:0] m;
    reg [11:0] r;
    reg        g, st;
    integer    sh, k;
    begin
        E = x[30:23] - 127;
        m = {1'b1, x[22:0]};
        if (x[30:23] == 0) fp_f2h = 16'h0;
        else if (E > 15)   fp_f2h = {x[31], 15'h7BFF};
        else if (E >= -14) begin
            r = m[23:13] + (m[12] & ((|m[11:0]) | m[13]));
            if (r[11]) E = E + 1;
            if (E > 15) fp_f2h = {x[31], 15'h7BFF};
            else        fp_f2h = {x[31], E[4:0] + 5'd15, r[11] ? 10'h0 : r[9:0]};
        end else begin
            sh = -E - 1;                                    // value in units of 2^-24 is m >> sh
            if (sh > 24) fp_f2h = 16'h0;
            else begin
                r  = m >> sh;
                g  = m[sh-1];
                st = 1'b0;
                for (k = 0; k < 24; k = k + 1)
                    if (k < sh - 1) st = st | m[k];
                r = r + (g & (st | r[0]));
                fp_f2h = (r == 0) ? 16'h0 : {x[31], 15'h0} | r;   // r == 1024 is the smallest normal
            end
        end
    end
endfunction

// Round to the nearest integer, ties to even (|x| < 256).
function signed [9:0] fp_rint;
    input [31:0] x;
    reg signed [11:0] E;
    reg [23:0] m;
    reg [9:0]  r;
    reg        g, st;
    integer    sh, k;
    begin
        E = x[30:23] - 127;
        m = {1'b1, x[22:0]};
        if (x[30:23] == 0 || E < -1) fp_rint = 0;
        else begin
            sh = 23 - E;
            r  = m >> sh;
            g  = m[sh-1];
            st = 1'b0;
            for (k = 0; k < 24; k = k + 1)
                if (k < sh - 1) st = st | m[k];
            r = r + (g & (st | r[0]));
            fp_rint = x[31] ? -$signed(r) : $signed(r);
        end
    end
endfunction

// floor(x) as an integer, clamped to +-16383.
function signed [15:0] fp_floor;
    input [31:0] x;
    reg signed [11:0] E;
    reg [23:0] m, t;
    reg        frac;
    integer    k;
    begin
        E = x[30:23] - 127;
        m = {1'b1, x[22:0]};
        if (x[30:23] == 0) fp_floor = 0;
        else if (E < 0)    fp_floor = x[31] ? -16'sd1 : 16'sd0;
        else if (E > 13)   fp_floor = x[31] ? -16'sd16384 : 16'sd16383;
        else begin
            t = m >> (23 - E);
            frac = 1'b0;
            for (k = 0; k < 24; k = k + 1)
                if (k < 23 - E) frac = frac | m[k];
            fp_floor = x[31] ? -$signed({1'b0, t[14:0]}) - frac : $signed({1'b0, t[14:0]});
        end
    end
endfunction

// Exact integer -> float32 (|n| < 2^15).
function [31:0] fp_i2f;
    input signed [15:0] n;
    reg [15:0] u;
    reg [23:0] m;
    integer    p, k;
    begin
        u = n[15] ? -n : n;
        p = 0;
        for (k = 0; k < 16; k = k + 1)
            if (u[k]) p = k;
        m = u << (23 - p);
        fp_i2f = (n == 0) ? FP_ZERO : {n[15], 8'd127 + p[7:0], m[22:0]};
    end
endfunction

// y * 2^n, exact unless it flushes or saturates.
function [31:0] fp_ldexp;
    input [31:0] y;
    input signed [15:0] n;
    reg signed [17:0] e;
    begin
        e = $signed({10'b0, y[30:23]}) + n;
        if (y[30:23] == 0 || e < 1) fp_ldexp = FP_ZERO;
        else if (e > 254)           fp_ldexp = {y[31], 31'h7F7FFFFF};
        else                        fp_ldexp = {y[31], e[7:0], y[22:0]};
    end
endfunction

