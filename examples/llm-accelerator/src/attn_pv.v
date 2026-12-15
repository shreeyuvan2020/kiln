// Attention's last step for one head: o[d] = dot8(p, v[:, d]) over the keys, up to 8 keys.
//
// With at most 8 keys every key is its own dot8 lane, so a lane holds exactly one product and needs no
// accumulation; the eight lanes still fold in the reference's order, ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)),
// with the missing keys left at +0. Values arrive dim-major (all keys of dimension 0, then dimension 1),
// so one output dimension is finished every T+7 cycles and nothing but the eight lanes is stored.
module attn_pv (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        p_we,
    input  wire [2:0]  p_addr,
    input  wire [31:0] p_data,
    input  wire [4:0]  n_keys,          // T <= 8
    input  wire        v_valid,
    input  wire [31:0] v_data,
    output reg         o_we,
    output reg  [3:0]  o_addr,
    output reg  [31:0] o_data,
    output reg         done,
    output wire        want          // ready for the next value
);
    localparam [3:0] IDLE = 4'd0, MUL = 4'd1, TREE = 4'd2, FIN = 4'd3;

    reg [31:0] p  [0:7];
    reg [31:0] l  [0:7];
    reg [31:0] t;
    reg [4:0]  nk;
    reg [2:0]  key;
    reg [3:0]  dim, k;
    reg [1:0]  st;
    integer n;

    always @(posedge clk) begin
        if (p_we) p[p_addr] <= p_data;
        if (start) nk <= n_keys;
    end

    // the one multiplier, then the seven tree adds
    reg  [31:0] opa, opb;
    reg         is_mul;
    wire [31:0] mul, add;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        is_mul = 1'b0;
        case (st)
            MUL:  begin is_mul = 1'b1; opa = p[key]; opb = v_data; end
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
            default: ;
        endcase
    end
    assign want = (st == MUL);
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    always @(posedge clk) begin
        o_we <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            st <= IDLE;
        end else begin
            case (st)
                IDLE: if (start) begin
                    key <= 3'd0;
                    dim <= 4'd0;
                    k   <= 4'd0;
                    // keys past the count are +0 lanes, as in dot8; they are never written otherwise
                    for (n = 0; n < 8; n = n + 1) l[n] <= 32'd0;
                    st  <= MUL;
                end
                MUL: if (v_valid) begin
                    l[key] <= mul;                       // lane = key: one product, no accumulation
                    if ({2'b00, key} + 5'd1 >= nk) begin      // 8 keys must not wrap to 0
                        k  <= 4'd0;
                        st <= TREE;
                    end else begin
                        key <= key + 3'd1;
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
                        4'd6: t    <= add;
                        default: ;
                    endcase
                    if (k == 4'd6) begin
                        o_we   <= 1'b1;
                        o_addr <= dim;
                        o_data <= add;
                        key    <= 3'd0;
                        if (dim == 4'd15) begin
                            st <= FIN;
                        end else begin
                            dim <= dim + 4'd1;
                            st  <= MUL;
                        end
                    end else begin
                        k <= k + 4'd1;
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
