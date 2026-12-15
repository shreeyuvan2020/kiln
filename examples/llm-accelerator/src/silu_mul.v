// SwiGLU's activation for one element, matching hwmath.silu_mul:
//
//   y = (g / (1 + exp(0 - g))) * u
//
// The exponential, the divide and both multiplies are the verified units, so the result is exact
// against the reference. ~62 cycles: 26 for the exponential, 30 for the divide, the rest sequencing.
module silu_mul (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [31:0] g,
    input  wire [31:0] u,
    output reg  [31:0] y,
    output reg         done
);
    localparam [31:0] ONE = 32'h3f800000;

    localparam [2:0] IDLE = 3'd0, EXPS = 3'd1, EXPW = 3'd2, ADDE = 3'd3,
                     DIVS = 3'd4, DIVW = 3'd5, MUL = 3'd6, FIN = 3'd7;

    reg [31:0] gr, ur, e, d, q;
    reg [2:0]  st;

    reg         exp_start, div_start;
    reg  [31:0] exp_x, div_a, div_b;
    wire [31:0] exp_y, div_y, mul, add;
    wire        exp_valid, div_done;

    fp_exp u_exp (.clk(clk), .rst(rst), .start(exp_start), .x(exp_x), .y(exp_y), .valid(exp_valid));
    fp_div u_div (.clk(clk), .rst(rst), .start(div_start), .a(div_a), .b(div_b), .y(div_y),
                  .done(div_done));

    reg  [31:0] opa, opb;
    reg         is_mul;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        is_mul = 1'b0;
        case (st)
            ADDE: begin opa = ONE; opb = e; end
            MUL:  begin is_mul = 1'b1; opa = q; opb = ur; end
            default: ;
        endcase
    end
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    always @(posedge clk) begin
        done <= 1'b0;
        exp_start <= 1'b0;
        div_start <= 1'b0;
        if (rst) begin
            st <= IDLE;
        end else begin
            case (st)
                IDLE: if (start) begin
                    gr <= g;
                    ur <= u;
                    st <= EXPS;
                end
                EXPS: begin
                    exp_start <= 1'b1;
                    exp_x <= {~gr[31], gr[30:0]};      // exp(0 - g)
                    st <= EXPW;
                end
                EXPW: if (exp_valid) begin
                    e  <= exp_y;
                    st <= ADDE;
                end
                ADDE: begin
                    d  <= add;                          // 1 + exp(-g)
                    st <= DIVS;
                end
                DIVS: begin
                    div_start <= 1'b1;
                    div_a <= gr;
                    div_b <= d;
                    st <= DIVW;
                end
                DIVW: if (div_done) begin
                    q  <= div_y;
                    st <= MUL;
                end
                MUL: begin
                    y  <= mul;
                    st <= FIN;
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
