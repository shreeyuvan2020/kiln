// One attention score: dot8(q, k) over 16 dimensions, times the scale, for one head and one key.
//
// dims 0..7 fill the eight lanes, then dims 8..15 add into the same lanes, in the reference's order;
// the lanes then fold as ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)) and the result is multiplied by the
// scale. The key streams in one value per cycle, so a score costs 16 multiply-adds, 7 folds and the
// scaling: 25 cycles.
module attn_score (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        q_we,
    input  wire [3:0]  q_addr,
    input  wire [31:0] q_data,
    input  wire        sc_we,
    input  wire [31:0] sc_data,
    input  wire        k_valid,
    input  wire [31:0] k_data,
    output reg         score_we,
    output reg  [31:0] score,
    output reg         done,
    output wire        want          // ready for the next key value
);
    localparam [2:0] IDLE = 3'd0, MUL = 3'd1, TREE = 3'd2, SCALE = 3'd3, FIN = 3'd4;

    reg [31:0] q [0:15];
    reg [31:0] l [0:7];
    reg [31:0] scale;
    reg [3:0]  d, k;
    reg [2:0]  st;
    integer n;

    always @(posedge clk) begin
        if (q_we)  q[q_addr] <= q_data;
        if (sc_we) scale <= sc_data;
    end

    reg  [31:0] opa, opb;
    wire [31:0] mul, add;
    // the lane adder sees the product in MUL and the lane pair in TREE / SCALE
    wire [31:0] lane_a, lane_b;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        case (st)
            MUL:  begin opa = q[d]; opb = k_data; end                 // q[d] * k[d]
            TREE: case (k)
                4'd0: begin opa = l[0]; opb = l[1]; end
                4'd1: begin opa = l[2]; opb = l[3]; end
                4'd2: begin opa = l[4]; opb = l[5]; end
                4'd3: begin opa = l[6]; opb = l[7]; end
                4'd4: begin opa = l[0]; opb = l[2]; end
                4'd5: begin opa = l[4]; opb = l[6]; end
                4'd6: begin opa = l[0]; opb = l[4]; end
                default: ;
            endcase
            SCALE: begin opa = l[0]; opb = scale; end                 // the folded sum times scale
            default: ;
        endcase
    end
    assign want = (st == MUL);
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(lane_a), .b(lane_b), .y(add));
    assign lane_a = (st == MUL) ? l[d[2:0]] : opa;
    assign lane_b = (st == MUL) ? mul        : opb;

    always @(posedge clk) begin
        score_we <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            st <= IDLE;
        end else begin
            case (st)
                IDLE: if (start) begin
                    d  <= 4'd0;
                    k  <= 4'd0;
                    for (n = 0; n < 8; n = n + 1) l[n] <= 32'd0;
                    st <= MUL;
                end
                MUL: if (k_valid) begin
                    l[d[2:0]] <= add;                                  // + q[d]*k[d]
                    if (d == 4'd15) begin
                        k  <= 4'd0;
                        st <= TREE;
                    end else begin
                        d  <= d + 4'd1;
                    end
                end
                TREE: begin
                    case (k)
                        4'd0: l[0] <= add;
                        4'd1: l[2] <= add;
                        4'd2: l[4] <= add;
                        4'd3: l[6] <= add;
                        4'd4: l[0] <= add;
                        4'd5: l[4] <= add;
                        4'd6: l[0] <= add;
                        default: ;
                    endcase
                    if (k == 4'd6) begin
                        st <= SCALE;
                    end else begin
                        k  <= k + 4'd1;
                    end
                end
                SCALE: begin
                    score_we <= 1'b1;
                    score    <= mul;
                    st       <= FIN;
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
