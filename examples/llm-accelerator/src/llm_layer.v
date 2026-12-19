// One llama layer position, end to end, from the units this repository verifies one by one.
//
//   h = rmsnorm(x, attn_norm)          q,k,v = W·h (Q8_0, weights streamed)      q,k = rope(q,k)
//   o = attention(q, k0,k1, v0,v1)     x = x + Wo·o                              h = rmsnorm(x, ffn_norm)
//   h = silu(Wg·h) * (Wu·h)            x = x + Wd·h
//
// Scope, stated plainly: one position (the second of two), two heads of 16, 32 wide, two keys.
// Position 0's k and v rows arrive from the host, so this is the second half of a two-token layer,
// not the prompt loop. Every matvec's weights stream in a row at a time, `phase` naming the tensor.
module llm_layer (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        x_we,
    input  wire [4:0]  x_addr,
    input  wire [31:0] x_data,
    input  wire        kv_we,
    input  wire        kv_sel,          // 0 = position 0's k, 1 = its v
    input  wire [4:0]  kv_addr,
    input  wire [31:0] kv_data,
    input  wire        nw_we,
    input  wire        nw_sel,          // 0 = attention norm, 1 = ffn norm
    input  wire [4:0]  nw_addr,
    input  wire [31:0] nw_data,
    input  wire        rp_we,
    input  wire [4:0]  rp_addr,
    input  wire [31:0] rp_data,
    input  wire        sc_we,
    input  wire [31:0] sc_data,
    output reg  [3:0]  phase,
    output wire        row_req,
    output wire [4:0]  row_idx,
    input  wire        w_valid,
    input  wire        w_scale,
    input  wire        w_last,
    input  wire [63:0] w_data,
    output wire        w_ready,
    output reg         y_valid,
    output reg  [4:0]  y_addr,
    output reg  [31:0] y_data,
    output reg         done
);
    localparam [3:0] PH_Q = 4'd1, PH_K = 4'd2, PH_V = 4'd3, PH_O = 4'd4,
                     PH_G = 4'd5, PH_U = 4'd6, PH_D = 4'd7;

    // ---- buffers
    reg [31:0] x  [0:31];
    reg [31:0] h  [0:31];
    reg [31:0] q  [0:31];
    reg [31:0] o  [0:31];
    reg [31:0] t  [0:31];
    reg [31:0] k0 [0:31], v0 [0:31], k1 [0:31], v1 [0:31];
    reg [31:0] nw0 [0:31], nw1 [0:31], rp [0:31];
    reg [31:0] ascale;

    always @(posedge clk) begin
        if (x_we)  x[x_addr]   <= x_data;
        if (nw_we) begin
            if (nw_sel) nw1[nw_addr] <= nw_data;
            else        nw0[nw_addr] <= nw_data;
        end
        if (rp_we) rp[rp_addr] <= rp_data;
        if (sc_we) ascale      <= sc_data;
        if (kv_we) begin
            if (kv_sel) v0[kv_addr] <= kv_data;
            else        k0[kv_addr] <= kv_data;
        end
    end

    // ---- the projection engine
    reg         mv_start, mv_aw, mv_rw, mv_re;
    reg  [4:0]  mv_aa, mv_ra;
    reg  [31:0] mv_ad, mv_rd;
    wire        mv_yv, mv_done;
    wire [4:0]  mv_ya;
    wire [31:0] mv_yd;
    matvec_block u_mv (
        .clk(clk), .rst(rst), .start(mv_start),
        .a_we(mv_aw), .a_addr(mv_aa), .a_data(mv_ad),
        .resid_we(mv_rw), .resid_addr(mv_ra), .resid_data(mv_rd), .resid_en(mv_re),
        .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data), .w_ready(w_ready),
        .y_valid(mv_yv), .y_addr(mv_ya), .y_data(mv_yd), .done(mv_done)
    );

    // ---- rmsnorm
    reg         rn_start, rn_xw, rn_ww, rn_ew, eps_done;
    reg  [4:0]  rn_xa, rn_wa;
    reg  [31:0] rn_xd, rn_wd;
    wire        rn_yv, rn_done;
    wire [4:0]  rn_ya;
    wire [31:0] rn_yd;
    rmsnorm u_norm (
        .clk(clk), .rst(rst), .start(rn_start),
        .x_we(rn_xw), .x_addr(rn_xa), .x_data(rn_xd),
        .w_we(rn_ww), .w_addr(rn_wa), .w_data(rn_wd),
        .eps_we(rn_ew), .eps_data(32'h3727c5ac),
        .y_we(rn_yv), .y_addr(rn_ya), .y_data(rn_yd), .done(rn_done)
    );

    // ---- rope
    reg         rp_start, rp_xw, rp_tw;
    reg  [4:0]  rp_xa, rp_ta;
    reg  [31:0] rp_xd, rp_td;
    wire        rp_yv, rp_done;
    wire [4:0]  rp_ya;
    wire [31:0] rp_yd;
    rope u_rope (
        .clk(clk), .rst(rst), .start(rp_start),
        .x_we(rp_xw), .x_addr(rp_xa), .x_data(rp_xd),
        .t_we(rp_tw), .t_addr(rp_ta), .t_data(rp_td),
        .y_we(rp_yv), .y_addr(rp_ya), .y_data(rp_yd), .done(rp_done)
    );

    // ---- attention head
    reg         ah_start, ah_qw, ah_scw;
    reg  [3:0]  ah_qa;
    reg  [31:0] ah_qd, ah_scd;
    reg  [4:0]  ah_nk;
    wire        ah_req, ah_owe, ah_done, ah_consume;
    wire [3:0]  ah_oa;
    wire [31:0] ah_od;
    wire [31:0] ah_data;
    reg  [127:0] att_sel;
    reg         head;
    attention_head u_head (
        .clk(clk), .rst(rst), .start(ah_start),
        .q_we(ah_qw), .q_addr(ah_qa), .q_data(ah_qd),
        .sc_we(ah_scw), .sc_data(ah_scd), .n_keys(ah_nk),
        .req(ah_req), .data(ah_data),
        .o_we(ah_owe), .o_addr(ah_oa), .o_data(ah_od), .done(ah_done), .consume(ah_consume)
    );

    // ---- silu
    reg         sl_start;
    reg  [31:0] sl_g, sl_u;
    wire [31:0] sl_y;
    wire        sl_done;
    silu_mul u_silu (.clk(clk), .rst(rst), .start(sl_start), .g(sl_g), .u(sl_u), .y(sl_y), .done(sl_done));

    // the head's stream: 16 k values per key, then 16 dimensions of values, keys innermost
    //
    // `att_sel` is a one-hot walker over the 64 stream slots for the current head, 128 bits so the
    // head is folded into the walker: slots 0..63 are head 0's entries, 64..127 are head 1's, and
    // every bit reads a fixed array entry. As a 6-bit index the low bit drove every read mux in
    // k0/k1/v0/v1 (~18k loads); as a 2:1 select the head bit still drove 64 entries (~2k loads).
    // Each bit now drives 32 AND gates and the slots OR together in a four-level tree.
    wire [31:0] sl [0:127];
    wire [31:0] r1 [0:31];
    wire [31:0] r2 [0:7];
    wire [31:0] r3 [0:1];
    genvar gi;
    generate
        for (gi = 0; gi < 128; gi = gi + 1) begin : g_slot
            if (gi < 16)
                assign sl[gi] = k0[gi % 16] & {32{att_sel[gi]}};
            else if (gi < 32)
                assign sl[gi] = k1[gi % 16] & {32{att_sel[gi]}};
            else if (gi < 64)
                assign sl[gi] = (gi % 2) ? (v1[(gi % 32) / 2] & {32{att_sel[gi]}})
                                         : (v0[(gi % 32) / 2] & {32{att_sel[gi]}});
            else if (gi < 80)
                assign sl[gi] = k0[16 + (gi % 16)] & {32{att_sel[gi]}};
            else if (gi < 96)
                assign sl[gi] = k1[16 + (gi % 16)] & {32{att_sel[gi]}};
            else
                assign sl[gi] = (gi % 2) ? (v1[16 + ((gi % 32) / 2)] & {32{att_sel[gi]}})
                                         : (v0[16 + ((gi % 32) / 2)] & {32{att_sel[gi]}});
        end
        for (gi = 0; gi < 32; gi = gi + 1)
            assign r1[gi] = sl[4*gi] | sl[4*gi+1] | sl[4*gi+2] | sl[4*gi+3];
        for (gi = 0; gi < 8; gi = gi + 1)
            assign r2[gi] = r1[4*gi] | r1[4*gi+1] | r1[4*gi+2] | r1[4*gi+3];
        for (gi = 0; gi < 2; gi = gi + 1)
            assign r3[gi] = r2[4*gi] | r2[4*gi+1] | r2[4*gi+2] | r2[4*gi+3];
    endgenerate
    assign ah_data = r3[0] | r3[1];

    // ---- sequencer
    localparam [4:0] S_IDLE = 5'd0,  S_N1S = 5'd1,  S_N1 = 5'd2,   S_MVA = 5'd3,  S_MVR = 5'd4,
                     S_MVS = 5'd5,   S_MVC = 5'd6,  S_RPS = 5'd7,  S_RPW = 5'd8,  S_RPC = 5'd9,
                     S_ATS = 5'd10,  S_ATW = 5'd11, S_ATC = 5'd12, S_SIS = 5'd13, S_SIW = 5'd14,
                     S_COPY = 5'd15, S_OUT = 5'd16, S_RS = 5'd17,  S_FIN = 5'd18, S_N1W = 5'd19;
    reg [4:0]  st;
    reg [4:0]  step;
    reg [5:0]  i;
    reg [4:0]  r;
    reg [3:0]  mv_ph;
    reg [2:0]  mv_dst;                  // 0 q, 1 k1, 2 v1, 3 o, 4 t (3 bits: 4 does not fit in 2)
    reg        mv_resid;
    reg        rp_dst;                  // 0 rope q, 1 rope k1
    integer n;

    always @(posedge clk) begin
        y_valid <= 1'b0;
        done <= 1'b0;
        rn_start <= 1'b0;
        rp_start <= 1'b0;
        ah_start <= 1'b0;
        sl_start <= 1'b0;
        mv_start <= 1'b0;
        // per-cycle defaults: everything the sequencer drives is nonblocking, so a state that wants a
        // value asserts it for the cycle and nothing races with a combinational block
        mv_aw <= 1'b0; mv_rw <= 1'b0; mv_re <= mv_resid;
        mv_aa <= 5'd0; mv_ra <= 5'd0; mv_ad <= 32'd0; mv_rd <= 32'd0;
        rn_xw <= 1'b0; rn_ww <= 1'b0; rn_xa <= 5'd0; rn_wa <= 5'd0; rn_xd <= 32'd0; rn_wd <= 32'd0;
        rp_xw <= 1'b0; rp_tw <= 1'b0; rp_xa <= 5'd0; rp_ta <= 5'd0; rp_xd <= 32'd0; rp_td <= 32'd0;
        ah_qw <= 1'b0; ah_scw <= 1'b0; ah_qa <= 4'd0; ah_qd <= 32'd0; ah_scd <= ascale;
        sl_g <= 32'd0; sl_u <= 32'd0;
        if (rst) begin
            st <= S_IDLE;
            phase <= 4'd0;
            i <= 6'd0;                  // X here would make every load loop skip itself
            r <= 5'd0;
            step <= 5'd0;
            mv_resid <= 1'b0;
            att_sel <= 128'd0;
            head <= 1'b0;
            rp_dst <= 1'b0;
            eps_done <= 1'b0;
            rn_ew <= 1'b0;
        end else begin
            if (!eps_done) begin
                rn_ew <= 1'b1;          // the model's epsilon, written once before any norm runs
                eps_done <= 1'b1;
            end else begin
                rn_ew <= 1'b0;
            end
            case (st)
                S_IDLE: if (start) begin
                    step <= 5'd0;
                    i <= 6'd0;
                    r <= 5'd0;
                    st   <= S_N1S;
                end
                S_N1S: begin
                    // load the row and the weight first: the unit's max pass reads x[i] as soon as it
                    // starts, and would otherwise read the values this state is still writing
                    if (i < 6'd32) begin
                        rn_xw <= 1'b1; rn_xa <= i[4:0]; rn_xd <= x[i[4:0]];
                        rn_ww <= 1'b1; rn_wa <= i[4:0]; rn_wd <= (step == 5'd10) ? nw1[i[4:0]] : nw0[i[4:0]];
                        i <= i + 6'd1;
                    end else begin
                        i <= 6'd0;
                        st <= S_N1;
                    end
                end
                S_N1: begin
                    rn_start <= 1'b1;          // one cycle, then wait in its own state
                    st <= S_N1W;
                end
                S_N1W: begin
                    if (rn_yv) h[rn_ya] <= rn_yd;
                    if (rn_done) begin
                        i <= 6'd0;
                        st <= S_MVA;
                    end
                end
                S_MVA: begin
                    if (i < 6'd32) begin
                        mv_aw <= 1'b1; mv_aa <= i[4:0];
                        mv_ad <= (mv_ph == PH_O) ? o[i[4:0]] : h[i[4:0]];
                        i <= i + 6'd1;
                    end else if (mv_resid) begin
                        i <= 6'd0;
                        st <= S_MVR;
                    end else begin
                        st <= S_MVS;
                    end
                end
                S_MVR: begin
                    if (i < 6'd32) begin
                        mv_rw <= 1'b1; mv_ra <= i[4:0]; mv_rd <= x[i[4:0]];
                        i <= i + 6'd1;
                    end else begin
                        st <= S_MVS;
                    end
                end
                S_MVS: begin
                    mv_start <= 1'b1;
                    phase <= mv_ph;
                    r <= 5'd0;
                    i <= 6'd0;
                    st <= S_MVC;
                end
                S_MVC: begin
                    if (mv_yv) begin
                        case (mv_dst)
                            3'd0: q[r]  <= mv_yd;
                            3'd1: k1[r] <= mv_yd;
                            3'd2: v1[r] <= mv_yd;
                            3'd3: o[r]  <= mv_yd;
                            default: t[r] <= mv_yd;
                        endcase
                        r <= r + 5'd1;
                    end
                    if (mv_done) st <= S_RS;
                end
                S_RPS: begin
                    if (i < 6'd32) begin
                        rp_xw <= 1'b1; rp_xa <= i[4:0]; rp_xd <= rp_dst ? k1[i[4:0]] : q[i[4:0]];
                        rp_tw <= 1'b1; rp_ta <= i[4:0]; rp_td <= rp[i[4:0]];
                        i <= i + 6'd1;
                    end else begin
                        i <= 6'd0;
                        st <= S_RPW;
                    end
                end
                S_RPW: begin
                    rp_start <= 1'b1;
                    st <= S_RPC;
                end
                S_RPC: begin
                    if (rp_yv) begin
                        if (rp_dst) k1[rp_ya] <= rp_yd;
                        else        q[rp_ya]  <= rp_yd;
                    end
                    if (rp_done) st <= S_RS;
                end
                S_ATS: begin
                    ah_nk <= 5'd2;              // stable before start, or the head latches an X count
                    if (i < 6'd16) begin
                        ah_qw <= 1'b1; ah_qa <= i[3:0];
                        ah_qd <= q[{head, i[3:0]}];
                        i <= i + 6'd1;
                    end else begin
                        i <= 6'd0;
                        att_sel <= head ? {64'd1, 64'd0} : {64'd0, 64'd1};
                        st <= S_ATW;
                    end
                end
                S_ATW: begin
                    ah_scw <= 1'b1;             // the head's scale register, before it starts
                    ah_start <= 1'b1;
                    st <= S_ATC;
                end
                S_ATC: begin
                    if (ah_consume) att_sel <= {att_sel[126:0], 1'b0};
                    if (ah_owe) o[{head, ah_oa}] <= ah_od;
                    if (ah_done) st <= S_RS;
                end
                S_SIS: begin
                    sl_start <= 1'b1;
                    sl_g <= q[i[4:0]];
                    sl_u <= o[i[4:0]];
                    st <= S_SIW;
                end
                S_SIW: if (sl_done) begin
                    h[i[4:0]] <= sl_y;
                    i <= i + 6'd1;
                    st <= (i == 6'd31) ? S_RS : S_SIS;
                end
                S_COPY: begin
                    x[i[4:0]] <= t[i[4:0]];
                    i <= i + 6'd1;
                    if (i == 6'd31) begin
                        i <= 6'd0;
                        st <= S_RS;
                    end
                end
                S_OUT: begin
                    y_valid <= 1'b1;
                    y_addr  <= i[4:0];
                    y_data  <= x[i[4:0]];
                    i <= i + 6'd1;
                    if (i == 6'd31) st <= S_FIN;
                end
                S_RS: begin
                    i <= 6'd0;
                    r <= 5'd0;
                    case (step)
                        5'd0: begin mv_ph <= PH_Q; mv_dst <= 3'd0; mv_resid <= 1'b0; st <= S_MVA; step <= 5'd1; end
                        5'd1: begin mv_ph <= PH_K; mv_dst <= 3'd1; st <= S_MVA; step <= 5'd2; end
                        5'd2: begin mv_ph <= PH_V; mv_dst <= 3'd2; st <= S_MVA; step <= 5'd3; end
                        5'd3: begin rp_dst <= 1'b0; st <= S_RPS; step <= 5'd4; end
                        5'd4: begin rp_dst <= 1'b1; st <= S_RPS; step <= 5'd5; end
                        5'd5: begin head <= 1'b0; st <= S_ATS; step <= 5'd6; end
                        5'd6: begin head <= 1'b1; st <= S_ATS; step <= 5'd7; end
                        5'd7: begin mv_ph <= PH_O; mv_dst <= 3'd4; mv_resid <= 1'b1; st <= S_MVA; step <= 5'd8; end
                        5'd8: begin st <= S_COPY; step <= 5'd9; end
                        5'd9: begin st <= S_N1S; step <= 5'd10; end
                        5'd10: begin mv_ph <= PH_G; mv_dst <= 3'd0; mv_resid <= 1'b0; st <= S_MVA; step <= 5'd11; end
                        5'd11: begin mv_ph <= PH_U; mv_dst <= 3'd3; st <= S_MVA; step <= 5'd12; end
                        5'd12: begin i <= 6'd0; st <= S_SIS; step <= 5'd13; end
                        5'd13: begin mv_ph <= PH_D; mv_dst <= 3'd4; mv_resid <= 1'b1; st <= S_MVA; step <= 5'd14; end
                        5'd14: begin st <= S_COPY; step <= 5'd15; end
                        5'd15: begin i <= 6'd0; st <= S_OUT; step <= 5'd16; end
                        default: st <= S_FIN;
                    endcase
                end
                S_FIN: begin
                    done <= 1'b1;
                    st   <= S_IDLE;
                end
                default: st <= S_FIN;
            endcase
        end
    end
endmodule
