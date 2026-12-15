// One attention head for one query position: scores, softmax, then the value matvec, driving the three
// verified units in hwmath.attention's order.
//
// The key and value rows stream in over one port: `req` asks for the next value, and the caller answers
// with `data` in the same cycle. The score phase consumes 16 values per key (one key's row), the softmax
// phase consumes none, and the value phase consumes 16 values per key in dimension-major order.
//
//   1. for each key j: attn_score(q, k_j), pushed straight into softmax
//   2. softmax over the T scores
//   3. attn_pv over the T probabilities and the streamed value rows
module attention_head (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        q_we,
    input  wire [3:0]  q_addr,
    input  wire [31:0] q_data,
    input  wire        sc_we,
    input  wire [31:0] sc_data,
    input  wire [4:0]  n_keys,
    output reg         req,
    input  wire [31:0] data,
    output wire        o_we,
    output wire [3:0]  o_addr,
    output wire [31:0] o_data,
    output reg         done,
    output wire        consume      // a stream value is taken this cycle: want && req, not req
);
    localparam [2:0] IDLE = 3'd0, SCORE = 3'd1, NLD = 3'd2, SMX0 = 3'd3, SMX1 = 3'd4,
                     PVS = 3'd5, PV = 3'd6, FIN = 3'd7;

    reg [2:0]  st;
    reg [2:0]  j;
    reg [4:0]  nk;
    reg        score_start, smx_start, pv_start;
    reg        smx_s_we, smx_n_we;
    reg [3:0]  smx_s_addr;
    reg [31:0] smx_s_data;
    reg [4:0]  smx_n_data;

    // ---- scores
    wire        score_we, score_done, score_want;
    wire [31:0] score;
    attn_score u_score (
        .clk(clk), .rst(rst), .start(score_start),
        .q_we(q_we), .q_addr(q_addr), .q_data(q_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .k_valid(score_want && req), .k_data(data),
        .score_we(score_we), .score(score), .done(score_done), .want(score_want)
    );

    // ---- softmax
    wire        smx_p_we, smx_done;
    wire [3:0]  smx_p_addr;
    wire [31:0] smx_p_data;
    softmax u_smx (
        .clk(clk), .rst(rst), .start(smx_start),
        .s_we(smx_s_we), .s_addr(smx_s_addr), .s_data(smx_s_data),
        .n_we(smx_n_we), .n_data(smx_n_data),
        .p_we(smx_p_we), .p_addr(smx_p_addr[2:0]), .p_data(smx_p_data), .done(smx_done)
    );

    // ---- probabilities times values
    wire        pv_done, pv_want;
    attn_pv u_pv (
        .clk(clk), .rst(rst), .start(pv_start),
        .p_we(smx_p_we), .p_addr(smx_p_addr[2:0]), .p_data(smx_p_data),
        .n_keys(nk), .v_valid(pv_want && req), .v_data(data),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(pv_done), .want(pv_want)
    );

    // req is "want, one cycle late" and stays high for a cycle after the last dim of a key, so the
    // caller must count the cycles a unit actually takes a value, not the request
    assign consume = (score_want && req) || (pv_want && req);

    always @(posedge clk) begin
        done <= 1'b0;
        score_start <= 1'b0;
        smx_start <= 1'b0;
        pv_start <= 1'b0;
        smx_s_we <= 1'b0;
        smx_n_we <= 1'b0;
        req <= 1'b0;
        if (rst) begin
            st <= IDLE;
        end else begin
            case (st)
                IDLE: if (start) begin
                    nk <= n_keys;
                    j  <= 3'd0;
                    score_start <= 1'b1;              // first key
                    st <= SCORE;
                end
                SCORE: begin
                    if (score_want) req <= 1'b1;      // ask for the next key value
                    if (score_we) begin
                        smx_s_we   <= 1'b1;           // this score is softmax input j
                        smx_s_addr <= {1'b0, j};
                        smx_s_data <= score;
                        if ({2'b00, j} + 3'd1 >= nk) begin
                            st <= NLD;
                        end else begin
                            j  <= j + 3'd1;
                            score_start <= 1'b1;      // next key
                        end
                    end
                end
                NLD: begin
                    smx_n_we   <= 1'b1;
                    smx_n_data <= nk;
                    st <= SMX0;
                end
                SMX0: begin
                    smx_start <= 1'b1;
                    st <= SMX1;
                end
                SMX1: if (smx_done) st <= PVS;
                PVS: begin
                    pv_start <= 1'b1;
                    st <= PV;
                end
                PV: begin
                    if (pv_want) req <= 1'b1;         // ask for the next value
                    if (pv_done) st <= FIN;
                end
                FIN: begin
                    done <= 1'b1;
                    st   <= IDLE;
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
