// Q8_0 matrix-vector engine: y = sum_b sumi_b * Mw_b * Ma_b * 2^(Ew_b + Ea_b - 2), the exact block
// product of kiln's quant.matvec_exact, rounded to float32 once (quant._round_f32: nearest even,
// below 2^-126 flushes to zero, above FLT_MAX saturates).
//
// The weight matrix is streamed, the activation vector is on chip. One row per `start`, and the weight
// port is ready/valid: hold a beat until w_ready is high. Each block is five beats — the first with
// w_scale set and the block's fp16 scale in w_data[15:0], then four beats of eight int8 weights
// (element j at bits [8j+7:8j]) — and the beat with w_last ends the row.
//
// The arithmetic is split so that no stage carries two multipliers: the scale beat multiplies the two
// fp16 mantissas into mwm, the four weight beats accumulate the integer block sum, then two fold cycles
// compute psum*mwm and add it into the accumulator, and a last cycle rounds. Unpipelined, the
// psum*Mw*Ma*2^sh chain measured 54 ns in sky130A and set the clock at about 12 MHz.
//
// The accumulator holds value * 2^48 in 64 bits, so |y| must stay below 2^15 (32768): every real
// activation in a llama layer is far inside that, and a larger result would wrap rather than saturate.
module qmv (
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire          w_valid,
    input  wire          w_scale,
    input  wire          w_last,
    input  wire [63:0]   w_data,
    input  wire [1279:0] aq,          // block k, element j at bits [256k + 8j + 7 : 256k + 8j]
    input  wire [79:0]   ad,          // fp16 scale of block k at bits [16k+15:16k]
    input  wire [4:0]    r_sel,       // residual element added to this row's result
    input  wire [31:0]   r_data,      // the residual value r_sel selects
    output wire          w_ready,
    output reg           busy,
    output reg           y_valid,
    output reg  [31:0]   y
);
    localparam [2:0] S_IDLE = 3'd0, S_RUN = 3'd1, S_TERM = 3'd2, S_ADD = 3'd3, S_ROUND = 3'd4,
                       S_RESID_A = 3'd5, S_RESID_B = 3'd6;

    reg  [2:0]  state;
    reg  [2:0]  blk;                  // block index 0..4
    reg  [1:0]  beat;                 // weight beat within the block, 0..3
    reg  signed [23:0] psum;          // running block sum, |psum| <= 32*127*127 < 2^19
    reg  [63:0] acc;
    reg  [255:0] ablk;                // this block's 32 activations, latched on the scale beat
    reg  signed [23:0] sum_r;         // the finished block sum, held for the fold
    reg  signed [23:0] mwm;           // product of the block's two fp16 mantissas
    reg  [5:0]  sh;                   // Ew + Ea - 2
    reg  signed [47:0] term_r;        // psum * mwm of the block just finished
    reg  [5:0]  sh_r;
    reg  [6:0]  n_r;                  // left shifts needed to normalise acc
    reg         s_r;                  // sign of acc
    reg         last_r;
    reg  [31:0] y0;                   // the rounded matvec result, before the residual add
    reg  [41:0] aligned_r;            // the adder's aligned sum, waiting for normalise and round

    // ---------------------------------------------------------------- eight MAC lanes
    // ablk is latched when the block's scale beat arrives, so blk only drives a mux into a register
    // instead of selecting into the multipliers: with the select in the MAC path, blk's 1280-bit fanout
    // was the critical path of the whole chip.
    wire [63:0] abytes = ablk[64 * beat +: 64];
    wire [7:0]  wv [0:7];
    wire [7:0]  av [0:7];
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_lane
            assign wv[j] = w_data[8 * j +: 8];
            assign av[j] = abytes[8 * j +: 8];
        end
    endgenerate

    wire signed [15:0] prod [0:7];
    generate
        for (j = 0; j < 8; j = j + 1) begin : g_prod
            assign prod[j] = $signed(wv[j]) * $signed(av[j]);
        end
    endgenerate
    wire signed [17:0] s01 = prod[0] + prod[1];
    wire signed [17:0] s23 = prod[2] + prod[3];
    wire signed [17:0] s45 = prod[4] + prod[5];
    wire signed [17:0] s67 = prod[6] + prod[7];
    wire signed [18:0] dot8 = (s01 + s23) + (s45 + s67);      // |dot8| <= 8*128*128 < 2^17
    wire signed [23:0] psum_next = psum + {{5{dot8[18]}}, dot8};

    // ---------------------------------------------------------------- fp16 parts
    // value = M * 2^(E - 25), M signed 11 bits, E >= 1 (quant.fp16_parts)
    function automatic [11:0] h_mant(input [15:0] h);
        begin
            h_mant = (h[14:10] == 0) ? {2'b00, h[9:0]} : {1'b0, 1'b1, h[9:0]};
            if (h[15]) h_mant = -h_mant;
        end
    endfunction
    function automatic [5:0] h_exp(input [15:0] h);
        h_exp = (h[14:10] == 0) ? 6'd1 : {1'b0, h[14:10]};
    endfunction

    wire [15:0]        ad_b = ad[16 * blk +: 16];
    wire signed [11:0] mw   = h_mant(w_data[15:0]);
    wire signed [11:0] ma   = h_mant(ad_b);
    wire signed [23:0] mwm_next = mw * ma;                    // |mwm| <= 2047^2 < 2^22
    wire signed [47:0] term_next = sum_r * mwm;               // |term| < 2^41
    wire signed [63:0] term_s = {{16{term_r[47]}}, term_r};
    wire signed [63:0] acc_next = acc + (term_s <<< sh_r);

    // ---------------------------------------------------------------- round acc * 2^-48 to float32
    // value = m2 * 2^-(n+48) with m2 in [2^63, 2^64), so the biased exponent is 142 - n. The top 24
    // bits of m2 are the mantissa, the next bit the guard and the rest the sticky. Split in two: one
    // cycle counts the leading zeros of the accumulator, the next shifts and rounds, because the whole
    // chain measured ~52 ns at the slow corner in sky130A.
    localparam [31:0] MAXF = 32'h7f7fffff;

    // how far to shift left so that bit 63 is set (0 for a zero input)
    function automatic [6:0] norm_shift(input [63:0] mag);
        reg [63:0] m2;
        integer    n;
        begin
            m2 = mag;
            n  = 0;
            if (!(|m2[63:32])) begin m2 = m2 << 32; n = n + 32; end
            if (!(|m2[63:48])) begin m2 = m2 << 16; n = n + 16; end
            if (!(|m2[63:56])) begin m2 = m2 << 8;  n = n + 8;  end
            if (!(|m2[63:60])) begin m2 = m2 << 4;  n = n + 4;  end
            if (!(|m2[63:62])) begin m2 = m2 << 2;  n = n + 2;  end
            if (!m2[63])       begin m2 = m2 << 1;  n = n + 1;  end
            norm_shift = n[6:0];
        end
    endfunction

    // shift by the counted amount, then round to nearest even
    function automatic [31:0] round_norm(input signed [63:0] v, input [6:0] n, input s);
        reg [63:0] mag, m2;
        reg [24:0] q;
        reg        grd, sty, up;
        integer    e;
        begin
            if (v == 64'd0) begin
                round_norm = 32'd0;
            end else begin
                mag = s ? -v : v;
                m2  = mag << n;
                grd = m2[39];
                sty = |m2[38:0];
                up  = grd & (sty | m2[40]);
                q   = {1'b0, m2[63:40]} + up;
                e   = 142 - n + q[24];
                if (q[24]) q = q >> 1;
                if (e <= 0)
                    round_norm = 32'd0;
                else if (e >= 255)
                    round_norm = {s, MAXF[30:0]};
                else
                    round_norm = {s, e[7:0], q[22:0]};
            end
        end
    endfunction

    // ---------------------------------------------------------------- residual add
    // Two cycles, matching the adder's own split: align and add, then normalise and round. Adding +0 is
    // exact, so a host that wants a plain matvec zeroes the residual buffer.

    // ---------------------------------------------------------------- sequencer
    assign w_ready = (state == S_RUN);

    always @(posedge clk) begin
        if (rst) begin
            state   <= S_IDLE;
            busy    <= 1'b0;
            y_valid <= 1'b0;
            y       <= 32'd0;
            blk     <= 3'd0;
            beat    <= 2'd0;
            psum    <= 24'd0;
            sum_r   <= 24'd0;
            acc     <= 64'd0;
            ablk    <= 256'd0;
            mwm     <= 24'd0;
            sh      <= 6'd0;
            term_r  <= 48'd0;
            sh_r    <= 6'd0;
            n_r     <= 7'd0;
            s_r     <= 1'b0;
            last_r  <= 1'b0;
            y0      <= 32'd0;
            aligned_r <= 42'd0;
        end else begin
            y_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (start) begin
                        busy  <= 1'b1;
                        blk   <= 3'd0;
                        beat  <= 2'd0;
                        psum  <= 24'd0;
                        sum_r <= 24'd0;
                        acc   <= 64'd0;
                        last_r <= 1'b0;
                        state <= S_RUN;
                    end
                end

                // one beat per cycle: the scale beat loads the block's activation data and its scale
                // product, the four weight beats accumulate the integer block sum
                S_RUN: begin
                    if (w_valid) begin
                        if (w_scale) begin
                            ablk <= aq[256 * blk +: 256];
                            mwm  <= mwm_next;
                            sh   <= h_exp(w_data[15:0]) + h_exp(ad_b) - 6'd2;
                        end else begin
                            psum <= psum_next;
                            if (beat == 2'd3) begin
                                sum_r <= psum_next;
                                psum  <= 24'd0;
                                beat  <= 2'd0;
                                blk   <= blk + 3'd1;
                                last_r <= w_last;
                                state <= S_TERM;
                            end else begin
                                beat <= beat + 2'd1;
                            end
                        end
                    end
                end

                // psum * (Mw * Ma)
                S_TERM: begin
                    term_r <= term_next;
                    sh_r   <= sh;
                    state  <= S_ADD;
                end

                // acc += term * 2^sh
                S_ADD: begin
                    acc   <= acc_next;
                    n_r   <= norm_shift(acc_next[63] ? -acc_next : acc_next);
                    s_r   <= acc_next[63];
                    state <= last_r ? S_ROUND : S_RUN;
                end

                S_ROUND: begin
                    y0    <= round_norm(acc, n_r, s_r);     // S_ADD already added the last term
                    state <= S_RESID_A;
                end

                // y = matvec + residual, in the adder's two stages
                S_RESID_A: begin
                    aligned_r <= fp_add_align(y0, r_data);
                    state     <= S_RESID_B;
                end

                S_RESID_B: begin
                    y       <= fp_add_norm(aligned_r);
                    y_valid <= 1'b1;
                    busy    <= 1'b0;
                    state   <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
