// Softmax over up to 16 float32 scores, matching hwmath.attention's sequence:
//
//   m = max(s_j);  e_j = exp(s_j - m);  denom = dot8(e, 1);  p_j = e_j / denom
//
// The denominator uses dot8's lane order: lane k sums e[k], e[k+8], then the eight lanes fold as
// ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)). The division is a real divide per element, not a multiply
// by a reciprocal, because those round differently. exp and div are the verified units, so the whole
// path is bit-exact against the reference.
//
// ~960 cycles for 16 scores: 16 max, 16 x (subtract + 26-cycle exp), 15 for the denominator, and
// 16 x (divide + write).
module softmax (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        s_we,
    input  wire [3:0]  s_addr,
    input  wire [31:0] s_data,
    input  wire        n_we,           // hard precondition: write n before start. `cnt` has one
    input  wire [4:0]  n_data,         // driver (this port), so until it is written it is X and the
                                       // unit would hang comparing against it rather than do nothing.
    output reg         p_we,
    output reg  [3:0]  p_addr,
    output reg  [31:0] p_data,
    output reg         done
);
    localparam [3:0] IDLE = 4'd0, MAX = 4'd1, SUB = 4'd2, EXPS = 4'd3, EXPW = 4'd4,
                     LANE = 4'd5, TREE = 4'd6, DIVS = 4'd7, DIVW = 4'd8, OUT = 4'd9,
                     FIN = 4'd10;

    reg [31:0] sc [0:15];
    reg [31:0] e  [0:15];
    reg [31:0] pp [0:15];
    reg [31:0] l  [0:7];
    reg [31:0] m, sum, t;
    reg [4:0]  cnt;         // number of scores
    reg [4:0]  j;
    reg [3:0]  k;
    reg [3:0]  st;

    always @(posedge clk) begin
        if (s_we) sc[s_addr] <= s_data;
        if (n_we) cnt <= n_data;
    end

    // ---- a > b for finite float32 bit patterns (NaN never reaches this unit)
    function automatic fgt(input [31:0] a, input [31:0] b);
        begin
            if (a[30:0] == 31'd0 && b[30:0] == 31'd0)
                fgt = 1'b0;                       // +-0 are equal
            else if (a[31] != b[31])
                fgt = b[31];                      // a positive, b negative
            else if (a[31])
                fgt = a[30:0] < b[30:0];          // both negative: smaller magnitude is larger
            else
                fgt = a[30:0] > b[30:0];
        end
    endfunction

    // ---- exp and div units
    reg         exp_start, div_start;
    reg  [31:0] exp_x, div_a, div_b;
    wire [31:0] exp_y, div_y;
    wire        exp_valid, div_done;

    fp_exp u_exp (.clk(clk), .rst(rst), .start(exp_start), .x(exp_x), .y(exp_y), .valid(exp_valid));
    fp_div u_div (.clk(clk), .rst(rst), .start(div_start), .a(div_a), .b(div_b), .y(div_y),
                  .done(div_done));

    // ---- the one adder: subtract, lane sums, tree
    reg  [31:0] opa, opb;
    wire [31:0] add;
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        case (st)
            SUB:  begin opa = sc[j[3:0]]; opb = {~m[31], m[30:0]}; end
            LANE: begin opa = ({1'b0, k} < cnt) ? e[k] : 32'd0;
                        opb = ({1'b0, k} + 5'd8 < cnt) ? e[k + 4'd8] : 32'd0; end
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

    always @(posedge clk) begin
        p_we <= 1'b0;
        done <= 1'b0;
        exp_start <= 1'b0;
        div_start <= 1'b0;
        if (rst) begin
            st <= IDLE;         // cnt has one driver: the n_we port above
        end else begin
            case (st)
                IDLE: if (start) begin
                    j <= 5'd1;
                    m <= sc[0];
                    st <= (cnt == 5'd0) ? FIN : MAX;
                end
                MAX: begin
                    if (j >= cnt) begin
                        j  <= 5'd0;
                        st <= SUB;
                    end else begin
                        if (fgt(sc[j[3:0]], m)) m <= sc[j[3:0]];
                        j  <= j + 5'd1;
                        st <= MAX;
                    end
                end
                SUB: begin
                    t  <= add;
                    st <= EXPS;
                end
                EXPS: begin
                    exp_start <= 1'b1;
                    exp_x <= t;
                    st <= EXPW;
                end
                EXPW: if (exp_valid) begin
                    e[j[3:0]] <= exp_y;
                    j <= j + 5'd1;
                    st <= (j + 5'd1 >= cnt) ? LANE : SUB;
                    k  <= 4'd0;
                end
                LANE: begin
                    l[k] <= add;
                    if (k == 4'd7) begin
                        k  <= 4'd0;
                        st <= TREE;
                    end else begin
                        k  <= k + 4'd1;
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
                        4'd6: sum  <= add;
                        default: ;
                    endcase
                    if (k == 4'd6) begin
                        k  <= 4'd0;
                        j  <= 5'd0;
                        st <= DIVS;
                    end else begin
                        k  <= k + 4'd1;
                    end
                end
                DIVS: begin
                    div_start <= 1'b1;
                    div_a <= e[j[3:0]];
                    div_b <= sum;
                    st <= DIVW;
                end
                DIVW: if (div_done) begin
                    pp[j[3:0]] <= div_y;
                    if (j + 5'd1 >= cnt) begin
                        j  <= 5'd0;                 // the output pass counts again from zero
                        st <= OUT;
                    end else begin
                        j  <= j + 5'd1;
                        st <= DIVS;
                    end
                end
                OUT: begin
                    p_we   <= 1'b1;
                    p_addr <= j[3:0];
                    p_data <= pp[j[3:0]];
                    if (j + 5'd1 >= cnt) begin
                        st <= FIN;
                    end else begin
                        j  <= j + 5'd1;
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
