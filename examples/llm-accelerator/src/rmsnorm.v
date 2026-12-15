// RMSNorm over 32 float32 values, matching hwmath.rmsnorm:
//
//   y = (x * 1/sqrt(dot8(x,x)/K + eps)) * w
//
// The dot product uses hwmath.dot8's order: lane j sums x[j], x[j+8], x[j+16], x[j+24] in that
// order, then the lanes fold as ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)). The division by K is a
// multiply by 1/32 (exact for every value a division by 32 would round to the same result), and
// 1/sqrt is a Newton iteration on the reciprocal square root, seeded from the exponent bits, so
// the result differs from hwmath's div(1, sqrt(z)) by at most a few ulps rather than being exact.
//
// One float operation per cycle through a single multiplier core and a single adder core.
// 163 cycles per row: 64 dot, 7 fold, 2 mean/eps, 1 seed, 20 Newton, 64 output.
module rmsnorm (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        x_we,
    input  wire [4:0]  x_addr,
    input  wire [31:0] x_data,
    input  wire        w_we,
    input  wire [4:0]  w_addr,
    input  wire [31:0] w_data,
    input  wire        eps_we,
    input  wire [31:0] eps_data,
    output reg         y_we,
    output reg  [4:0]  y_addr,
    output reg  [31:0] y_data,
    output reg         done
);
    localparam [31:0] INV32   = 32'h3d000000;   // 0.03125 = 1/32
    localparam [31:0] HALF    = 32'h3f000000;   // 0.5
    localparam [31:0] ONEHALF = 32'h3fc00000;   // 1.5

    localparam [3:0] IDLE = 4'd0, MULP = 4'd1, ACC = 4'd2, TREE = 4'd3, MEAN = 4'd4,
                     ADDE = 4'd5, SEED = 4'd6, NEWT = 4'd7, OUTM = 4'd8, OUTW = 4'd9,
                     DONE = 4'd10;

    reg [31:0] x [0:31];
    reg [31:0] w [0:31];
    reg [31:0] eps;
    reg [31:0] s [0:7];                 // dot8 lanes, then the fold tree
    reg [31:0] p, t, z, rr;             // product, scratch, mean+eps, reciprocal sqrt
    reg [4:0]  i;
    reg [2:0]  j, k;
    reg [3:0]  st;

    always @(posedge clk) begin
        if (x_we)   x[x_addr] <= x_data;
        if (w_we)   w[w_addr] <= w_data;
        if (eps_we) eps <= eps_data;
    end

    // one operation per cycle: the state (and j) pick the operands, and both cores see them
    reg [31:0] opa, opb;
    reg        is_mul;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        is_mul = 1'b0;
        case (st)
            MULP: begin is_mul = 1'b1; opa = x[i]; opb = x[i]; end
            ACC:  begin opa = s[i[2:0]]; opb = p; end
            TREE: case (j)
                3'd0: begin opa = s[0]; opb = s[1]; end
                3'd1: begin opa = s[2]; opb = s[3]; end
                3'd2: begin opa = s[4]; opb = s[5]; end
                3'd3: begin opa = s[6]; opb = s[7]; end
                3'd4: begin opa = s[0]; opb = s[2]; end
                3'd5: begin opa = s[4]; opb = s[6]; end
                3'd6: begin opa = s[0]; opb = s[4]; end
            endcase
            MEAN: begin is_mul = 1'b1; opa = s[0]; opb = INV32; end
            ADDE: begin opa = t; opb = eps; end
            NEWT: case (j)
                3'd0: begin is_mul = 1'b1; opa = rr; opb = rr; end            // y*y
                3'd1: begin is_mul = 1'b1; opa = z;  opb = t; end             // z*y*y
                3'd2: begin is_mul = 1'b1; opa = t;  opb = HALF; end          // 0.5*z*y*y
                3'd3: begin opa = ONEHALF; opb = {~t[31], t[30:0]}; end       // 1.5 - ...
                3'd4: begin is_mul = 1'b1; opa = rr; opb = t; end             // y*(...)
            endcase
            OUTM: begin is_mul = 1'b1; opa = x[i]; opb = rr; end
            OUTW: begin is_mul = 1'b1; opa = t; opb = w[i]; end
            default: ;
        endcase
    end

    wire [31:0] mul, add;
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    integer n;
    always @(posedge clk) begin
        y_we <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            st <= IDLE;
            i  <= 5'd0;
            j  <= 3'd0;
            k  <= 3'd0;
            for (n = 0; n < 8; n = n + 1) s[n] <= 32'd0;
        end else begin
            case (st)
                IDLE: if (start) begin
                    i <= 5'd0;
                    j <= 3'd0;
                    for (n = 0; n < 8; n = n + 1) s[n] <= 32'd0;
                    st <= MULP;
                end
                MULP: begin
                    p  <= mul;
                    st <= ACC;
                end
                ACC: begin
                    s[i[2:0]] <= add;
                    i <= i + 5'd1;
                    st <= (i == 5'd31) ? TREE : MULP;
                end
                TREE: begin
                    case (j)
                        3'd0: s[0] <= add;
                        3'd1: s[2] <= add;
                        3'd2: s[4] <= add;
                        3'd3: s[6] <= add;
                        3'd4: s[0] <= add;
                        3'd5: s[4] <= add;
                        3'd6: s[0] <= add;
                    endcase
                    j  <= j + 3'd1;
                    st <= (j == 3'd6) ? MEAN : TREE;
                end
                MEAN: begin
                    t  <= mul;                  // dot / 32
                    st <= ADDE;
                end
                ADDE: begin
                    z  <= add;                  // + eps
                    st <= SEED;
                end
                SEED: begin
                    rr <= 32'h5f3759df - (z >> 1);
                    j  <= 3'd0;
                    k  <= 3'd0;
                    st <= NEWT;
                end
                NEWT: begin
                    case (j)
                        3'd0: t  <= mul;
                        3'd1: t  <= mul;
                        3'd2: t  <= mul;
                        3'd3: t  <= add;
                        3'd4: rr <= mul;
                    endcase
                    if (j == 3'd4) begin
                        j  <= 3'd0;
                        k  <= k + 3'd1;
                        st <= (k == 3'd3) ? OUTM : NEWT;
                        i  <= 5'd0;
                    end else begin
                        j <= j + 3'd1;
                    end
                end
                OUTM: begin
                    t  <= mul;                  // x * r
                    st <= OUTW;
                end
                OUTW: begin
                    y_we   <= 1'b1;
                    y_addr <= i;
                    y_data <= mul;              // (x * r) * w
                    i      <= i + 5'd1;
                    st     <= (i == 5'd31) ? DONE : OUTM;
                end
                DONE: begin
                    done <= 1'b1;
                    st   <= IDLE;
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
