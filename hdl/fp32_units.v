// Pipelined float32 units (semantics: fp32.vh / vivado_llm.hwmath). Each takes one operation per
// cycle and returns it LAT cycles later together with the tag that came in with it.
`timescale 1ns/1ps

// y = a / b, correctly rounded (restoring division, one quotient bit per stage). b != 0.
module fp_div #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   a, b,
    input  wire [TW-1:0] tag_in,
    output reg  [31:0]   y,
    output reg  [TW-1:0] tag_out
);
    `include "fp32.vh"
    localparam N = 26, LAT = N + 2;
    reg [24:0]        r   [0:N];
    reg [26:0]        q   [0:N];
    reg [23:0]        d   [0:N];
    reg signed [11:0] e   [0:N];
    reg               s   [0:N];
    reg               z   [0:N];
    reg               hi  [0:N];
    reg [TW-1:0]      tag [0:N];

    wire [23:0] ma = {1'b1, a[22:0]}, mb = {1'b1, b[22:0]};
    always @(posedge clk) begin                     // stage 0: first quotient bit (ma >= mb)
        hi[0]  <= ma >= mb;
        r[0]   <= (ma >= mb) ? ma - mb : ma;
        q[0]   <= (ma >= mb);
        d[0]   <= mb;
        e[0]   <= a[30:23] - b[30:23] + ((ma >= mb) ? 127 : 126);
        s[0]   <= a[31] ^ b[31];
        z[0]   <= (a[30:23] == 0);
        tag[0] <= tag_in;
    end
    genvar i;
    generate
        for (i = 1; i <= N; i = i + 1) begin : stage
            wire [25:0] t = {r[i-1], 1'b0};
            always @(posedge clk) begin
                r[i]   <= (t >= d[i-1]) ? t - d[i-1] : t;
                q[i]   <= {q[i-1][25:0], t >= d[i-1]};
                {d[i], e[i], s[i], z[i], hi[i], tag[i]} <= {d[i-1], e[i-1], s[i-1], z[i-1], hi[i-1], tag[i-1]};
            end
        end
    endgenerate
    always @(posedge clk) begin                     // round
        if (z[N])       y <= FP_ZERO;
        else if (hi[N]) y <= fp_round(s[N], e[N], q[N][26:3], q[N][2], (|q[N][1:0]) | (r[N] != 0));
        else            y <= fp_round(s[N], e[N], q[N][25:2], q[N][1], q[N][0] | (r[N] != 0));
        tag_out <= tag[N];
    end
endmodule

// y = sqrt(a), correctly rounded (digit-by-digit, one root bit per stage). a >= 0.
module fp_sqrt #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   a,
    input  wire [TW-1:0] tag_in,
    output reg  [31:0]   y,
    output reg  [TW-1:0] tag_out
);
    `include "fp32.vh"
    localparam N = 25, LAT = N + 2;
    reg [49:0]        x   [0:N];     // radicand, consumed two bits per stage from the top
    reg [26:0]        rem [0:N];
    reg [24:0]        rt  [0:N];
    reg [8:0]         e   [0:N];
    reg               z   [0:N];
    reg [TW-1:0]      tag [0:N];

    always @(posedge clk) begin                     // stage 0: scale so the exponent is even
        x[0]   <= a[23] ? {1'b1, a[22:0], 26'b0} >> 1 : {1'b1, a[22:0], 26'b0};
        rem[0] <= 0;
        rt[0]  <= 0;
        e[0]   <= (a[30:23] + 9'd127) >> 1;
        z[0]   <= (a[30:23] == 0);
        tag[0] <= tag_in;
    end
    genvar i;
    generate
        for (i = 1; i <= N; i = i + 1) begin : stage
            wire [27:0] rm = {rem[i-1][25:0], x[i-1][49:48]};   // rem <= 2*root < 2^26
            wire [27:0] t  = {rt[i-1], 2'b01};
            always @(posedge clk) begin
                rem[i] <= (rm >= t) ? rm - t : rm;
                rt[i]  <= {rt[i-1][23:0], rm >= t};
                x[i]   <= x[i-1] << 2;
                {e[i], z[i], tag[i]} <= {e[i-1], z[i-1], tag[i-1]};
            end
        end
    endgenerate
    always @(posedge clk) begin
        y <= z[N] ? FP_ZERO : fp_round(1'b0, {3'b0, e[N]}, rt[N][24:1], rt[N][0], rem[N] != 0);
        tag_out <= tag[N];
    end
endmodule

// y = exp(x): the fixed operation sequence of hwmath.exp. Every float add and multiply takes 4
// pipeline stages (fp_add_pipe, fp_mul_pipe) so the unit runs at 250 MHz on UltraScale+; values
// needed later ride along in delay lines. Comments give the cycle at which each value is ready.
module fp_exp #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   x,
    input  wire [TW-1:0] tag_in,
    output reg  [31:0]   y,
    output reg  [TW-1:0] tag_out
);
    `include "fp32.vh"
    localparam LAT = 75;
    localparam [31:0] LOG2E = 32'h3FB8AA3B, HALF = 32'h3F000000;
    localparam [31:0] C1 = 32'h3F318000, C2 = 32'hB95E8083;
    localparam [31:0] P0 = 32'h39506967, P1 = 32'h3AB743CE, P2 = 32'h3C088908,
                      P3 = 32'h3D2AA9C1, P4 = 32'h3E2AAAAA, P5 = 32'h3F000000;
    localparam [31:0] HI = 32'h42B17218, LO = 32'hC2AEAC50;

    // range reduction: n = floor(x * log2e + 0.5), r = x - n*C1 - n*C2
    wire [31:0] t, t2, nc1, nc2, nc2_18, x14, x74, r, r2;
    wire [15:0] n74;
    wire [TW-1:0] tag74;
    reg signed [15:0] n9;
    reg [31:0]  nf10;
    fp_mul_pipe m_t  (clk, x, LOG2E, t);                                   //  4: t = x * log2e
    fp_add_pipe a_t2 (clk, t, HALF, t2);                                   //  8: t + 0.5
    always @(posedge clk) begin
        n9   <= fp_floor(t2);                                              //  9: n
        nf10 <= fp_i2f(n9);                                                // 10: float(n)
    end
    fp_mul_pipe m_c1 (clk, nf10, C1, nc1);                                 // 14: n*C1
    fp_mul_pipe m_c2 (clk, nf10, C2, nc2);                                 // 14: n*C2
    fp_delay #(32, 14) d_x14 (clk, x, x14);
    fp_add_pipe a_r  (clk, x14, {~nc1[31], nc1[30:0]}, r);                 // 18: r = x - n*C1
    fp_delay #(32, 4) d_c2 (clk, nc2, nc2_18);
    fp_add_pipe a_r2 (clk, r, {~nc2_18[31], nc2_18[30:0]}, r2);            // 22: r -= n*C2

    // polynomial: y = ((((P0*r + P1)*r + P2)*r + P3)*r + P4)*r + P5; y = y*r*r + r + 1
    wire [31:0] z, z62, r30, r38, r46, r54, r66;
    wire [31:0] y8, y9, y10, y11, y12, y13, y14, y15, y16, y17, y18, y19, y20;
    fp_mul_pipe m_z   (clk, r2, r2, z);                                    // 26: z = r*r
    fp_mul_pipe m_y8  (clk, P0, r2, y8);                                   // 26
    fp_delay #(32, 8) d_r30 (clk, r2,  r30);
    fp_delay #(32, 8) d_r38 (clk, r30, r38);
    fp_delay #(32, 8) d_r46 (clk, r38, r46);
    fp_delay #(32, 8) d_r54 (clk, r46, r54);
    fp_delay #(32, 12) d_r66 (clk, r54, r66);
    fp_delay #(32, 36) d_z62 (clk, z, z62);
    fp_add_pipe a_y9  (clk, y8,  P1,  y9);                                 // 30
    fp_mul_pipe m_y10 (clk, y9,  r30, y10);                                // 34
    fp_add_pipe a_y11 (clk, y10, P2,  y11);                                // 38
    fp_mul_pipe m_y12 (clk, y11, r38, y12);                                // 42
    fp_add_pipe a_y13 (clk, y12, P3,  y13);                                // 46
    fp_mul_pipe m_y14 (clk, y13, r46, y14);                                // 50
    fp_add_pipe a_y15 (clk, y14, P4,  y15);                                // 54
    fp_mul_pipe m_y16 (clk, y15, r54, y16);                                // 58
    fp_add_pipe a_y17 (clk, y16, P5,  y17);                                // 62
    fp_mul_pipe m_y18 (clk, y17, z62, y18);                                // 66: y*z
    fp_add_pipe a_y19 (clk, y18, r66, y19);                                // 70: + r
    fp_add_pipe a_y20 (clk, y19, FP_ONE, y20);                             // 74: + 1

    fp_delay #(32, 60) d_x74 (clk, x14, x74);
    fp_delay #(16, 65) d_n74 (clk, n9, n74);
    fp_delay #(TW, 74) d_tag (clk, tag_in, tag74);
    always @(posedge clk) begin                                            // 75: y * 2^n
        if (fp_gt(x74, HI))      y <= 32'h7F7FFFFF;
        else if (fp_gt(LO, x74)) y <= FP_ZERO;
        else                     y <= fp_ldexp(y20, n74);
        tag_out <= tag74;
    end
endmodule

// y = fp_add(a, b) of fp32.vh, 4 cycles later, one operation per cycle.
module fp_add_pipe (input wire clk, input wire [31:0] a, b, output reg [31:0] y);
    `include "fp32.vh"
    // A1: order the operands by magnitude
    wire [23:0] ma = (a[30:23] == 0) ? 24'h0 : {1'b1, a[22:0]};
    wire [23:0] mb = (b[30:23] == 0) ? 24'h0 : {1'b1, b[22:0]};
    wire        sw = {b[30:23], mb} > {a[30:23], ma};
    reg         s1, sub1;
    reg [7:0]   e1, d1;
    reg [23:0]  mh1, ml1;
    always @(posedge clk) begin
        s1   <= sw ? b[31] : a[31];
        sub1 <= a[31] ^ b[31];
        e1   <= sw ? b[30:23] : a[30:23];
        d1   <= sw ? b[30:23] - a[30:23] : a[30:23] - b[30:23];
        mh1  <= sw ? mb : ma;
        ml1  <= sw ? ma : mb;
    end

    // A2: align the smaller operand (3 extra bits, sticky in the last) and add
    wire [26:0] bx = {ml1, 3'b000};
    wire [26:0] bs = bx >> d1;
    wire        st = |(bx & ~({27{1'b1}} << d1));
    wire [26:0] bal = (d1 > 26) ? 27'd1 : {bs[26:1], bs[0] | st};
    reg [27:0]  S2;
    reg         s2, byp2;
    reg [7:0]   e2;
    reg [31:0]  bv2;
    always @(posedge clk) begin
        S2   <= sub1 ? {1'b0, mh1, 3'b000} - {1'b0, bal} : {1'b0, mh1, 3'b000} + {1'b0, bal};
        s2   <= s1;
        e2   <= e1;
        byp2 <= (mh1 == 0) || (ml1 == 0);                 // a zero operand: no rounding needed
        bv2  <= (mh1 == 0) ? FP_ZERO : {s1, e1, mh1[22:0]};
    end

    // A3: normalize
    reg [4:0]  lz;
    reg [27:0] sn;
    integer    k;
    reg        s3, z3, byp3, g3, st3;
    reg signed [11:0] e3;
    reg [23:0] m3;
    reg [31:0] bv3;
    always @(posedge clk) begin
        lz = 0;
        for (k = 0; k < 27; k = k + 1)
            if (S2[k]) lz = 26 - k;
        sn = S2 << lz;
        if (S2[27]) begin
            e3 <= {4'b0, e2} + 12'd1;  m3 <= S2[27:4];  g3 <= S2[3];  st3 <= |S2[2:0];
        end else begin
            e3 <= {4'b0, e2} - {7'b0, lz};  m3 <= sn[26:3];  g3 <= sn[2];  st3 <= |sn[1:0];
        end
        {s3, z3, byp3, bv3} <= {s2, S2 == 0, byp2, bv2};
    end

    // A4: round
    always @(posedge clk) y <= byp3 ? bv3 : z3 ? FP_ZERO : fp_round(s3, e3, m3, g3, st3);
endmodule

// y = fp_mul(a, b) of fp32.vh, 4 cycles later, one operation per cycle.
module fp_mul_pipe (input wire clk, input wire [31:0] a, b, output reg [31:0] y);
    `include "fp32.vh"
    reg [47:0] p1, p2;                                    // two registers: DSP MREG and PREG
    reg        s1, s2, s3, z1, z2, z3, g3, st3;
    reg signed [11:0] e1, e2, e3;
    reg [23:0] m3;
    always @(posedge clk) begin
        p1 <= {1'b1, a[22:0]} * {1'b1, b[22:0]};
        s1 <= a[31] ^ b[31];
        e1 <= a[30:23] + b[30:23] - 127;
        z1 <= a[30:23] == 0 || b[30:23] == 0;
        {p2, s2, e2, z2} <= {p1, s1, e1, z1};
        if (p2[47]) begin e3 <= e2 + 1; m3 <= p2[47:24]; g3 <= p2[23]; st3 <= |p2[22:0]; end
        else        begin e3 <= e2;     m3 <= p2[46:23]; g3 <= p2[22]; st3 <= |p2[21:0]; end
        {s3, z3} <= {s2, z2};
        y <= z3 ? FP_ZERO : fp_round(s3, e3, m3, g3, st3);
    end
endmodule

// q = d delayed by N >= 1 cycles.
module fp_delay #(parameter W = 32, N = 1) (input wire clk, input wire [W-1:0] d, output wire [W-1:0] q);
    reg [W-1:0] r [0:N-1];
    integer i;
    always @(posedge clk) begin
        r[0] <= d;
        for (i = 1; i < N; i = i + 1) r[i] <= r[i-1];
    end
    assign q = r[N-1];
endmodule
