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

// y = exp(x): the fixed operation sequence of hwmath.exp, one operation per stage.
module fp_exp #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   x,
    input  wire [TW-1:0] tag_in,
    output reg  [31:0]   y,
    output reg  [TW-1:0] tag_out
);
    `include "fp32.vh"
    localparam LAT = 21;
    localparam [31:0] LOG2E = 32'h3FB8AA3B, HALF = 32'h3F000000;
    localparam [31:0] C1 = 32'h3F318000, C2 = 32'hB95E8083;
    localparam [31:0] P0 = 32'h39506967, P1 = 32'h3AB743CE, P2 = 32'h3C088908,
                      P3 = 32'h3D2AA9C1, P4 = 32'h3E2AAAAA, P5 = 32'h3F000000;
    localparam [31:0] HI = 32'h42B17218, LO = 32'hC2AEAC50;

    // per stage: input x, n (integer and float), reduced r, z = r*r, polynomial y
    reg [31:0]        sx [1:20], sr [1:20], sz [1:20], sy [1:20], snf [1:20];
    reg signed [15:0] sn [1:20];
    reg [TW-1:0]      st [1:20];
    integer k;
    always @(posedge clk) begin
        for (k = 2; k <= 20; k = k + 1)
            {sx[k], sr[k], sz[k], sy[k], snf[k], sn[k], st[k]} <= {sx[k-1], sr[k-1], sz[k-1], sy[k-1], snf[k-1], sn[k-1], st[k-1]};
        // stage-specific results override the copied values
        sx[1] <= x;  st[1] <= tag_in;  sy[1] <= fp_mul(x, LOG2E);               // t = x * log2e
        sy[2] <= fp_add(sy[1], HALF);                                            // t + 0.5
        sn[3] <= fp_floor(sy[2]);  snf[3] <= fp_i2f(fp_floor(sy[2]));            // n = floor(t + 0.5)
        sr[4] <= fp_mul(snf[3], C1);
        sr[5] <= fp_sub(sx[4], sr[4]);                                           // r = x - n*C1
        sz[6] <= fp_mul(snf[5], C2);
        sr[7] <= fp_sub(sr[6], sz[6]);                                           // r -= n*C2
        sz[8] <= fp_mul(sr[7], sr[7]);  sy[8] <= fp_mul(P0, sr[7]);              // z = r*r; y = P0*r
        sy[9]  <= fp_add(sy[8], P1);
        sy[10] <= fp_mul(sy[9], sr[9]);
        sy[11] <= fp_add(sy[10], P2);
        sy[12] <= fp_mul(sy[11], sr[11]);
        sy[13] <= fp_add(sy[12], P3);
        sy[14] <= fp_mul(sy[13], sr[13]);
        sy[15] <= fp_add(sy[14], P4);
        sy[16] <= fp_mul(sy[15], sr[15]);
        sy[17] <= fp_add(sy[16], P5);
        sy[18] <= fp_mul(sy[17], sz[17]);                                        // y*z
        sy[19] <= fp_add(sy[18], sr[18]);                                        // + r
        sy[20] <= fp_add(sy[19], FP_ONE);                                        // + 1
        if (fp_gt(sx[20], HI))      y <= 32'h7F7FFFFF;
        else if (fp_gt(LO, sx[20])) y <= FP_ZERO;
        else                        y <= fp_ldexp(sy[20], sn[20]);
        tag_out <= st[20];
    end
endmodule
