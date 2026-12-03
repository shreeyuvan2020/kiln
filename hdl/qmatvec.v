// Quantized matrix-vector engine: Q4_0 (or Q8_0) weights x Q8_0 activations -> float32.
//
// Bit-exact with vivado_llm.quant.matvec_exact. Per output row:
//     y = fp32( sum_b sumi_b * d_w[b] * d_a[b] ),   sumi_b = sum_j w_j * q_j
// Each fp16 scale is an integer mantissa M times 2^(E-25), so every block term is the integer
// sumi * M_w * M_a shifted left by E_w + E_a - 2 (0..58). The terms are summed exactly in a
// 128-bit accumulator and rounded to float32 once (nearest, ties to even): the result does not
// depend on summation order. y = acc * 2^-48 is always a normal float32 (or +0).
//
// Usage: write the input vector's Q8_0 blocks with a_we (block index a_addr), then stream the
// weight blocks row-major, one per cycle with w_valid, raising w_last on each row's last block.
// Every row yields one y_valid pulse, in order, PIPE cycles after its last block. Do not write
// activations while weight blocks are streaming. Fully pipelined: one block per cycle.
//
// Block encodings (as in the GGUF file, byte j at bits [8j+7:8j]):
//   Q4_0 (W_BITS=4): w_qs 128 bits, byte j = element j (low nibble) | element j+16 (high nibble) << 4,
//                    value = nibble - 8
//   Q8_0 (W_BITS=8): w_qs 256 bits, byte j = element j (int8)
//   activations:     a_qs 256 bits of int8; *_d are IEEE fp16 scales (inf/NaN not supported)
`timescale 1ns/1ps
module qmatvec #(
    parameter W_BITS = 4,      // 4 = Q4_0 weights, 8 = Q8_0 weights
    parameter MAX_NB = 256,    // maximum blocks per row (input length / 32)
    parameter AW     = 8       // address bits for MAX_NB
) (
    input  wire                 clk,
    input  wire                 rst,
    input  wire                 a_we,
    input  wire [AW-1:0]        a_addr,
    input  wire [15:0]          a_d,
    input  wire [255:0]         a_qs,
    input  wire                 w_valid,
    input  wire                 w_last,
    input  wire [15:0]          w_d,
    input  wire [32*W_BITS-1:0] w_qs,
    output reg                  y_valid,
    output reg  [31:0]          y
);
    localparam PIPE = 13;  // w_last -> y_valid latency in cycles

    // ---------------------------------------------------------------- S0: fetch activation block
    reg [271:0]         amem [0:MAX_NB-1];
    reg [AW-1:0]        blk;
    reg                 s0_v, s0_first, s0_last;
    reg [15:0]          s0_wd, s0_ad;
    reg [32*W_BITS-1:0] s0_wqs;
    reg [255:0]         s0_aqs;

    always @(posedge clk) begin
        if (a_we) amem[a_addr] <= {a_d, a_qs};
        if (w_valid) {s0_ad, s0_aqs} <= amem[blk];
        s0_wd <= w_d;
        s0_wqs <= w_qs;
        s0_first <= (blk == 0);
        s0_last <= w_last;
        if (rst) begin
            blk <= 0;
            s0_v <= 1'b0;
        end else begin
            s0_v <= w_valid;
            if (w_valid) blk <= w_last ? {AW{1'b0}} : blk + 1'b1;
        end
    end

    // ---------------------------------------------------------------- R0: register the RAM output
    // A plain register after the synchronous read, so synthesis can use the block RAM's output
    // register instead of starting the product logic at the RAM's slow clock-to-out.
    reg                 r0_v, r0_first, r0_last;
    reg [15:0]          r0_wd, r0_ad;
    reg [32*W_BITS-1:0] r0_wqs;
    reg [255:0]         r0_aqs;
    always @(posedge clk) begin
        {r0_ad, r0_aqs} <= {s0_ad, s0_aqs};
        {r0_wd, r0_wqs, r0_first, r0_last} <= {s0_wd, s0_wqs, s0_first, s0_last};
        r0_v <= rst ? 1'b0 : s0_v;
    end

    // ---------------------------------------------------------------- P1: the 32 products
    wire signed [7:0] wv [0:31];
    wire signed [7:0] av [0:31];
    reg  signed [15:0] p1_prod [0:31];
    reg  [15:0]        p1_wd, p1_ad;
    reg                p1_v, p1_first, p1_last;
    genvar j;
    generate
        for (j = 0; j < 32; j = j + 1) begin : unpack
            assign av[j] = r0_aqs[8*j+7:8*j];
            if (W_BITS == 8) begin : q8
                assign wv[j] = r0_wqs[8*j+7:8*j];
            end else if (j < 16) begin : q4_lo
                assign wv[j] = {{4{~r0_wqs[8*j+3]}}, ~r0_wqs[8*j+3], r0_wqs[8*j+2:8*j]};       // nibble - 8
            end else begin : q4_hi
                assign wv[j] = {{4{~r0_wqs[8*(j-16)+7]}}, ~r0_wqs[8*(j-16)+7], r0_wqs[8*(j-16)+6:8*(j-16)+4]};
            end
            always @(posedge clk) p1_prod[j] <= wv[j] * av[j];
        end
    endgenerate
    always @(posedge clk) begin
        {p1_wd, p1_ad, p1_first, p1_last} <= {r0_wd, r0_ad, r0_first, r0_last};
        p1_v <= rst ? 1'b0 : r0_v;
    end

    // fp16 -> signed 12-bit integer mantissa and effective exponent max(e, 1)
    function signed [11:0] f16_m;
        input [15:0] h;
        reg [10:0] m;
        begin
            m = {(h[14:10] != 0), h[9:0]};
            f16_m = h[15] ? -$signed({1'b0, m}) : $signed({1'b0, m});
        end
    endfunction
    function [4:0] f16_e;
        input [15:0] h;
        f16_e = (h[14:10] == 0) ? 5'd1 : h[14:10];
    endfunction

    // ---------------------------------------------------------------- Q1: sums of 4
    reg signed [17:0] q1_sum [0:7];
    reg signed [11:0] q1_mw, q1_ma;
    reg        [5:0]  q1_sh;
    reg               q1_v, q1_first, q1_last;
    integer g;
    always @(posedge clk) begin
        for (g = 0; g < 8; g = g + 1)
            q1_sum[g] <= (p1_prod[4*g] + p1_prod[4*g+1]) + (p1_prod[4*g+2] + p1_prod[4*g+3]);
        q1_mw <= f16_m(p1_wd);
        q1_ma <= f16_m(p1_ad);
        q1_sh <= f16_e(p1_wd) + f16_e(p1_ad) - 6'd2;
        {q1_first, q1_last} <= {p1_first, p1_last};
        q1_v <= rst ? 1'b0 : p1_v;
    end

    // ---------------------------------------------------------------- S1: sums of 8
    reg signed [19:0] s1_part [0:3];
    reg signed [11:0] s1_mw, s1_ma;
    reg        [5:0]  s1_sh;
    reg               s1_v, s1_first, s1_last;
    always @(posedge clk) begin
        for (g = 0; g < 4; g = g + 1)
            s1_part[g] <= q1_sum[2*g] + q1_sum[2*g+1];
        {s1_mw, s1_ma, s1_sh, s1_first, s1_last} <= {q1_mw, q1_ma, q1_sh, q1_first, q1_last};
        s1_v <= rst ? 1'b0 : q1_v;
    end

    // ---------------------------------------------------------------- S2: sumi, M_w * M_a
    reg signed [19:0] s2_sumi;
    reg signed [23:0] s2_mm;
    reg        [5:0]  s2_sh;
    reg               s2_v, s2_first, s2_last;
    always @(posedge clk) begin
        s2_sumi <= s1_part[0] + s1_part[1] + s1_part[2] + s1_part[3];
        s2_mm <= s1_mw * s1_ma;
        {s2_sh, s2_first, s2_last} <= {s1_sh, s1_first, s1_last};
        s2_v <= rst ? 1'b0 : s1_v;
    end

    // ---------------------------------------------------------------- S3: term = sumi * M_w * M_a
    reg signed [43:0] s3_term;
    reg        [5:0]  s3_sh;
    reg               s3_v, s3_first, s3_last;
    always @(posedge clk) begin
        s3_term <= s2_sumi * s2_mm;
        {s3_sh, s3_first, s3_last} <= {s2_sh, s2_first, s2_last};
        s3_v <= rst ? 1'b0 : s2_v;
    end

    // ---------------------------------------------------------------- S4: align to the accumulator
    wire signed [127:0] s3_ext = s3_term;
    reg  signed [127:0] s4_t;
    reg                 s4_v, s4_first, s4_last;
    always @(posedge clk) begin
        s4_t <= s3_ext <<< s3_sh;
        {s4_first, s4_last} <= {s3_first, s3_last};
        s4_v <= rst ? 1'b0 : s3_v;
    end

    // ---------------------------------------------------------------- S5: exact accumulation
    reg  signed [127:0] acc, n1_acc;
    reg                 n1_v;
    wire signed [127:0] acc_next = (s4_first ? 128'sd0 : acc) + s4_t;
    always @(posedge clk) begin
        if (s4_v) acc <= acc_next;
        n1_acc <= acc_next;
        n1_v <= rst ? 1'b0 : (s4_v & s4_last);
    end

    // ---------------------------------------------------------------- N2: sign / magnitude
    reg         n2_sign, n2_v;
    reg [126:0] n2_mag;
    always @(posedge clk) begin
        n2_sign <= n1_acc[127];
        n2_mag <= n1_acc[127] ? -n1_acc[126:0] : n1_acc[126:0];
        n2_v <= rst ? 1'b0 : n1_v;
    end

    // ---------------------------------------------------------------- N3: leading one
    reg         n3_sign, n3_v, n3_zero;
    reg [126:0] n3_mag;
    reg [6:0]   n3_msb;
    integer k;
    always @(posedge clk) begin
        n3_msb <= 0;
        for (k = 0; k < 127; k = k + 1)
            if (n2_mag[k]) n3_msb <= k;
        n3_zero <= (n2_mag == 0);
        {n3_sign, n3_mag} <= {n2_sign, n2_mag};
        n3_v <= rst ? 1'b0 : n2_v;
    end

    // ---------------------------------------------------------------- N4: normalize, round bits
    reg         n4_sign, n4_v, n4_zero, n4_up;
    reg [23:0]  n4_keep;
    reg [7:0]   n4_exp;
    wire [126:0] n3_norm = n3_mag << (7'd126 - n3_msb);   // leading one at bit 126
    always @(posedge clk) begin
        n4_keep <= n3_norm[126:103];
        // round to nearest, ties to even: guard and (sticky or lsb)
        n4_up <= n3_norm[102] & ((|n3_norm[101:0]) | n3_norm[103]);
        n4_exp <= n3_msb + 8'd79;  // value = mag * 2^-48: biased exponent = msb - 48 + 127
        {n4_sign, n4_zero} <= {n3_sign, n3_zero};
        n4_v <= rst ? 1'b0 : n3_v;
    end

    // ---------------------------------------------------------------- N5: pack float32
    wire [24:0] n4_m = n4_keep + n4_up;
    always @(posedge clk) begin
        if (n4_zero)
            y <= 32'h0;
        else if (n4_m[24])                                     // rounding carried into a new bit
            y <= {n4_sign, n4_exp + 8'd1, 23'h0};
        else
            y <= {n4_sign, n4_exp, n4_m[22:0]};
        y_valid <= rst ? 1'b0 : n4_v;
    end
endmodule
