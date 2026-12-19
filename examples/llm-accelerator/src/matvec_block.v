// One 32-row Q8_0 matvec, end to end: quantise the activation on chip, then stream the weight rows
// from the host one at a time and write the 32 results.
//
// The host answers `row_req` for `row_idx` with that row's four 64-bit words (eight Q8_0 values each),
// the last carrying `w_last`; the block pulses the engine's start and waits for the row's result.
// This is the sequencing half of the layer top, kept on its own so it can be checked against a real
// projection before a whole layer depends on it.
module matvec_block (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        a_we,
    input  wire [4:0]  a_addr,
    input  wire [31:0] a_data,
    input  wire        resid_we,
    input  wire [4:0]  resid_addr,
    input  wire [31:0] resid_data,
    input  wire        resid_en,
    output reg         row_req,
    output reg  [4:0]  row_idx,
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
    localparam [2:0] IDLE = 3'd0, QW = 3'd1, QS = 3'd2, QW2 = 3'd3, MV = 3'd4, FIN = 3'd5;

    reg [31:0] act [0:31];
    reg [31:0] res [0:31];      // qmv takes the residual element directly; the buffer lives here
    reg [5:0]  i;               // 6 bits: 32 does not fit in 5
    reg [4:0]  r;
    reg        started;
    reg [2:0]  st;

    always @(posedge clk) begin
        if (a_we) act[a_addr] <= a_data;
        if (resid_we) res[resid_addr] <= resid_data;
    end

    reg         qmv_start;
    reg  [1279:0] aq_r;         // the engine takes the quantised activation as a flat bus
    reg  [79:0]   ad_r;
    wire        qmv_yv;
    wire [31:0] qmv_y;
    qmv u_qmv (
        .clk(clk), .rst(rst), .start(qmv_start),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data), .w_ready(w_ready),
        .aq(aq_r), .ad(ad_r),
        .r_sel(resid_en ? r : 5'd0), .r_data(resid_en ? res[r] : 32'd0),
        .y_valid(qmv_yv), .y(qmv_y)
    );

    reg         qt_start, qt_xw;
    reg  [4:0]  qt_xa;
    reg  [31:0] qt_xd;
    wire        qt_dw, qt_qw, qt_done;
    wire [15:0] qt_dd;
    wire [1:0]  qt_qs;
    wire [63:0] qt_qd;
    quantize u_quant (
        .clk(clk), .rst(rst), .start(qt_start),
        .x_we(qt_xw), .x_addr(qt_xa), .x_data(qt_xd),
        .d_we(qt_dw), .d_data(qt_dd), .q_we(qt_qw), .q_sel(qt_qs), .q_data(qt_qd), .done(qt_done)
    );

    // Synthesis drops `initial`, so this only keeps simulation defined. What actually keeps aq_r and
    // ad_r defined in silicon is the order of the sequencer: the quantiser writes every block and the
    // scale before start, and the engine samples them at start. If that order ever changes, simulation
    // will still pass and the chip will not.
    initial begin
        aq_r = 1280'd0;
        ad_r = 80'd0;
    end

    always @(posedge clk) begin
        if (qt_qw) aq_r[64*qt_qs +: 64] <= qt_qd;
        if (qt_dw) ad_r <= {64'd0, qt_dd};      // one block: every other scale is +0, not undriven
    end

    always @(posedge clk) begin
        y_valid <= 1'b0;
        done <= 1'b0;
        qmv_start <= 1'b0;
        qt_start <= 1'b0;
        qt_xw <= 1'b0;
        row_req <= 1'b0;
        if (rst) begin
            st      <= IDLE;
            started <= 1'b0;        // X here would make `if (!started)` false forever
        end else begin
            case (st)
                IDLE: if (start) begin
                    i  <= 6'd0;
                    r  <= 5'd0;
                    started <= 1'b0;
                    st <= QW;
                end
                QW: begin
                    // load the whole row first: the quantiser's max pass reads x[i] while this would
                    // still be writing it, and would see zeros
                    if (i < 6'd32) begin
                        qt_xw <= 1'b1; qt_xa <= i[4:0]; qt_xd <= act[i[4:0]];
                        i <= i + 6'd1;
                    end else begin
                        st <= QS;
                    end
                end
                QS: begin
                    qt_start <= 1'b1;
                    i <= 6'd0;
                    st <= QW2;
                end
                QW2: if (qt_done) st <= MV;
                MV: begin
                    row_req <= 1'b1;                // held until the row's result arrives
                    if (!started) begin
                        qmv_start <= 1'b1;          // start first, then the host streams the beats
                        row_idx   <= r;
                        started   <= 1'b1;
                    end
                    if (qmv_yv) begin
                        y_valid <= 1'b1;
                        y_addr  <= r;
                        y_data  <= qmv_y;
                        r       <= r + 5'd1;
                        started <= 1'b0;
                        if (r == 5'd31) st <= FIN;
                    end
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
