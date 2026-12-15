// Q8_0 quantisation of one 32-value row, matching kiln.quant.quantize_q8_0 in hardware float32:
//
//   amax = max|x|;  d = f2h(amax / 127);  inv = 127 / amax;  q_i = rint(x_i * inv)
//
// The division, the reciprocal and the multiply are the verified units; rint is the classic
// add-2^23 trick, which rounds to nearest even exactly like np.rint; f2h rounds to nearest even into
// fp16, keeps fp16 subnormals and saturates at 65504. A row is one block (32 values), which is what a
// 32-wide model needs; the scale is emitted once and the 32 int8 values as four 64-bit words.
module quantize (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        x_we,
    input  wire [4:0]  x_addr,
    input  wire [31:0] x_data,
    output reg         d_we,
    output reg  [15:0] d_data,
    output reg         q_we,
    output reg  [1:0]  q_sel,
    output reg  [63:0] q_data,
    output reg         done
);
    localparam [31:0] C127 = 32'h42fe0000;          // 127.0
    localparam [31:0] MAGIC_P = 32'h4b000000;       // +2^23
    localparam [31:0] MAGIC_N = 32'hcb000000;       // -2^23

    localparam [3:0] IDLE = 4'd0, MAX = 4'd1, DIVD = 4'd2, DIVW = 4'd3, DIVI = 4'd4,
                     DIVIW = 4'd5, MULS = 4'd6, RINT = 4'd7, EMIT = 4'd8, FIN = 4'd9;

    reg [31:0] x [0:31];
    reg [31:0] amax, inv, d32, t;
    reg [4:0]  i;
    reg [2:0]  k;                                   // element inside the current word
    reg [1:0]  w;                                   // which 64-bit word
    reg [63:0] acc;
    reg [3:0]  st;

    always @(posedge clk) if (x_we) x[x_addr] <= x_data;

    // ---- float32 -> fp16 bits, round to nearest even, fp16 subnormals, saturate at 65504
    function automatic [15:0] f2h(input [31:0] f);
        reg        s;
        reg [7:0]  e;
        reg [22:0] m;
        reg [10:0] r;
        reg        grd, sty;
        reg signed [9:0] eu;
        reg [24:0] sig;
        reg [4:0]  sh;
        reg [24:0] keep, half;
        begin
            s  = f[31];
            e  = f[30:23];
            m  = f[22:0];
            eu = $signed({1'b0, e}) - 10'sd127;
            if (e == 8'd0) begin
                f2h = 16'd0;                        // +0 (canon has flushed f32 subnormals)
            end else if (eu > 10'sd15) begin
                f2h = {s, 15'h7bff};                // 65504
            end else if (eu >= -10'sd14) begin
                r   = m[22:13];
                grd = m[12];
                sty = |m[11:0];
                r   = r + (grd & (sty | r[0]));
                if (r[10])
                    f2h = {s, (eu + 10'sd16), 10'd0};      // mantissa carry bumps the exponent
                else
                    f2h = {s, (eu + 10'sd15), r[9:0]};
            end else if (eu < -10'sd24) begin
                f2h = {s, 15'd0};                   // below the smallest fp16 subnormal
            end else begin
                // subnormal: value = 1.m * 2^eu, and the fp16 mantissa counts 2^-24 units, so the
                // 24-bit significand shifts by -(eu+1), not by -14-eu
                sig  = {1'b1, m};
                sh   = 5'(-1 - eu);
                keep = sig >> sh;
                half = (25'd1 << (sh - 5'd1));
                if ((sig & ((25'd1 << sh) - 25'd1)) > half ||
                    ((sig & ((25'd1 << sh) - 25'd1)) == half && keep[0]))
                    keep = keep + 25'd1;
                f2h = {s, 5'd0, keep[9:0]};
            end
        end
    endfunction

    // ---- the one multiplier and the one adder
    reg  [31:0] opa, opb;
    wire [31:0] mul, add;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        case (st)
            MULS: begin opa = x[i]; opb = inv; end
            RINT: begin opa = t; opb = t[31] ? MAGIC_N : MAGIC_P; end
            default: ;
        endcase
    end
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    reg         div_start;
    reg  [31:0] div_a, div_b;
    wire [31:0] div_y;
    wire        div_done;
    fp_div u_div (.clk(clk), .rst(rst), .start(div_start), .a(div_a), .b(div_b), .y(div_y),
                  .done(div_done));

    // the rounded integer, from the magic-constant sum: bits(s) - bits(magic)
    wire [31:0] rmagic = t[31] ? MAGIC_N : MAGIC_P;
    wire [31:0] rbits  = add - rmagic;
    wire [8:0]  rint9  = t[31] ? -{1'b0, rbits[7:0]} : {1'b0, rbits[7:0]};

    always @(posedge clk) begin
        d_we <= 1'b0;
        q_we <= 1'b0;
        done <= 1'b0;
        div_start <= 1'b0;
        if (rst) begin
            st <= IDLE;
        end else begin
            case (st)
                IDLE: if (start) begin
                    amax <= 32'd0;
                    i    <= 5'd0;
                    st   <= MAX;
                end
                MAX: begin
                    if ({1'b0, x[i][30:0]} > {1'b0, amax[30:0]}) amax <= {1'b0, x[i][30:0]};
                    if (i == 5'd31) begin
                        st <= DIVD;
                    end else begin
                        i  <= i + 5'd1;
                    end
                end
                DIVD: begin
                    div_start <= 1'b1;
                    div_a <= amax;
                    div_b <= C127;
                    st <= DIVW;
                end
                DIVW: if (div_done) begin
                    d32 <= div_y;
                    d_we <= 1'b1;
                    d_data <= f2h(div_y);
                    st <= DIVI;
                end
                DIVI: begin
                    if (amax[30:0] == 31'd0) begin
                        inv <= 32'd0;
                        i   <= 5'd0;
                        k   <= 3'd0;
                        w   <= 2'd0;
                        acc <= 64'd0;
                        st  <= MULS;
                    end else begin
                        div_start <= 1'b1;
                        div_a <= C127;
                        div_b <= amax;
                        st <= DIVIW;
                    end
                end
                DIVIW: if (div_done) begin
                    inv <= div_y;
                    i   <= 5'd0;
                    k   <= 3'd0;
                    w   <= 2'd0;
                    acc <= 64'd0;
                    st  <= MULS;
                end
                MULS: begin
                    t  <= mul;
                    st <= RINT;
                end
                RINT: begin
                    acc[k * 8 +: 8] <= rint9[7:0];
                    if (k == 3'd7) begin
                        st <= EMIT;                 // a full word: write it out
                    end else begin
                        k  <= k + 3'd1;
                        i  <= i + 5'd1;
                        st <= MULS;
                    end
                end
                EMIT: begin
                    q_we   <= 1'b1;
                    q_sel  <= w;
                    q_data <= acc;
                    acc    <= 64'd0;
                    k      <= 3'd0;
                    i      <= i + 5'd1;
                    if (w == 2'd3) begin
                        st <= FIN;
                    end else begin
                        w  <= w + 2'd1;
                        st <= MULS;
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
