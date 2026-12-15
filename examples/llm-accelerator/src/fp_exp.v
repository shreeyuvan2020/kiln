// IEEE-754 binary32 exponential, bit-identical to kiln's hwmath.exp by repeating its operation
// sequence in float32:
//
//   n = floor(x*LOG2E + 0.5); r = (x - n*C1) - n*C2; z = r*r
//   y = (((((P0*r + P1)*r + P2)*r + P3)*r + P4)*r + P5)*z + r + 1
//   out = ldexp(y, n), clamped: x > HI -> FLT_MAX, x < LO -> 0
//
// Every step rounds to float32 like the reference, including the two-part ln2 and the Horner chain,
// so results match bit-for-bit rather than to a tolerance. The exponent scale is applied by adding n
// to the exponent field, with the reference's flush and saturation.
//
// One float operation per state: 26 cycles from start to valid.
module fp_exp (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [31:0] x,
    output reg  [31:0] y,
    output reg         valid
);
    localparam [31:0] LOG2E = 32'h3fb8aa3b, C1 = 32'h3f318000, C2 = 32'hb95e8083,
                      P0 = 32'h39506967, P1 = 32'h3ab743ce, P2 = 32'h3c088908,
                      P3 = 32'h3d2aa9c1, P4 = 32'h3e2aaaaa, P5 = 32'h3f000000,
                      HALF = 32'h3f000000, ONE = 32'h3f800000, NEG1 = 32'hbf800000,
                      MAXF = 32'h7f7fffff;
    // Float comparisons on bit patterns: an integer compare (signed or not) gets the negative half
    // backwards, because a more negative float has a larger magnitude field. HI is positive and LO
    // is negative, so test the sign and then compare magnitudes.
    localparam [30:0] HI_MAG = 31'h42b17218;   // 88.72283905206835
    localparam [30:0] LO_MAG = 31'h42aeac50;   // |−87.33654475055310|

    localparam [4:0] S_IDLE = 5'd0,  S_L2E = 5'd1,  S_SUM = 5'd2,   S_TRUNC = 5'd3,
                     S_FLOOR = 5'd4, S_C1 = 5'd5,   S_R1 = 5'd6,    S_C2 = 5'd7,
                     S_R2 = 5'd8,    S_Z = 5'd9,
                     S_H0 = 5'd10, S_H1 = 5'd11, S_H2 = 5'd12, S_H3 = 5'd13,
                     S_H4 = 5'd14, S_H5 = 5'd15, S_H6 = 5'd16, S_H7 = 5'd17,
                     S_H8 = 5'd18, S_H9 = 5'd19, S_H10 = 5'd20, S_H11 = 5'd21,
                     S_MZ = 5'd22, S_AR = 5'd23, S_A1 = 5'd24, S_OUT = 5'd25;

    wire [31:0] mul, add;   // the two cores' outputs, selected by the state
    reg [31:0] xr;          // the argument, for the final clamps
    reg [31:0] nf;          // n as a float32
    reg [31:0] r, z, yy, t;
    reg [31:0] trunc_f;     // x*LOG2E + 0.5 with its fraction cleared
    reg        frac_nz;     // ... and whether anything was cleared
    reg signed [9:0] ni;    // n as an integer, for the exponent add
    reg [4:0]  st;
    reg [31:0] opa, opb;
    reg        is_mul;

    // ---- truncation toward zero, and floor by subtracting one when the value is negative and inexact
    wire [7:0]  te = t[30:23];
    wire [23:0] tm = {1'b1, t[22:0]};
    wire signed [8:0] tu = $signed({1'b0, te}) - 9'sd127;
    // 23-bit slices: the mask is 24 bits wide, and a 24-bit third concatenand would make the
    // concatenation 33 bits and silently drop the top exponent bit
    wire [23:0] mask24    = (24'h1 << (8'd23 - tu[7:0])) - 24'h1;
    wire [22:0] drop_mask = mask24[22:0];
    wire [22:0] keep_mask = ~mask24[22:0];
    reg  [31:0] trunc_w;
    reg         frac_w;
    always @* begin
        trunc_w = 32'd0;
        frac_w  = 1'b0;
        if (te == 8'd0 || tu < 0) begin
            trunc_w = {t[31], 31'd0};               // |t| < 1: trunc is +-0
            frac_w  = (t[30:0] != 31'd0);           // anything below 1.0 is a fraction
        end else if (tu >= 9'sd24) begin
            trunc_w = t;
            frac_w  = 1'b0;
        end else begin
            trunc_w = {t[31], te, tm[22:0] & keep_mask};
            frac_w  = |(tm[22:0] & drop_mask);
        end
    end

    // ---- float32 -> integer for a value that is already an integer of magnitude below 2^10
    function automatic signed [9:0] f2i(input [31:0] f);
        reg signed [8:0] e;
        reg [23:0] m;
        begin
            e = $signed({1'b0, f[30:23]}) - 9'sd127;
            m = {1'b1, f[22:0]};
            if (f[30:23] == 8'd0 || e < 0)
                f2i = 10'sd0;
            else if (e >= 9'sd10)
                f2i = f[31] ? -10'sd1023 : 10'sd1023;
            else
                f2i = f[31] ? -$signed({1'b0, m[23:0]} >> (9'sd23 - e))
                            :  $signed({1'b0, m[23:0]} >> (9'sd23 - e));
        end
    endfunction

    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        is_mul = 1'b0;
        case (st)
            S_L2E: begin is_mul = 1'b1; opa = xr; opb = LOG2E; end     // x*LOG2E
            S_SUM: begin opa = t; opb = HALF; end                      // + 0.5
            S_FLOOR: begin opa = trunc_f; opb = NEG1; end              // -1 if negative and inexact
            S_C1: begin is_mul = 1'b1; opa = nf; opb = C1; end
            S_R1: begin opa = xr; opb = {~t[31], t[30:0]}; end         // x - n*C1
            S_C2: begin is_mul = 1'b1; opa = nf; opb = C2; end
            S_R2: begin opa = r; opb = {~t[31], t[30:0]}; end          // - n*C2
            S_Z:  begin is_mul = 1'b1; opa = r; opb = r; end           // z = r*r
            S_H0: begin is_mul = 1'b1; opa = yy; opb = r; end
            S_H1: begin opa = t; opb = P1; end
            S_H2: begin is_mul = 1'b1; opa = yy; opb = r; end
            S_H3: begin opa = t; opb = P2; end
            S_H4: begin is_mul = 1'b1; opa = yy; opb = r; end
            S_H5: begin opa = t; opb = P3; end
            S_H6: begin is_mul = 1'b1; opa = yy; opb = r; end
            S_H7: begin opa = t; opb = P4; end
            S_H8: begin is_mul = 1'b1; opa = yy; opb = r; end
            S_H9: begin opa = t; opb = P5; end
            S_H10: begin is_mul = 1'b1; opa = yy; opb = z; end         // *z
            S_H11: begin opa = t; opb = r; end                         // + r
            S_MZ: begin opa = t; opb = ONE; end                        // + 1
            default: ;
        endcase
    end

    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    // ---- ldexp(y, n): add n to the exponent, flush below 2^-126, saturate at FLT_MAX
    // ni is signed: zero-extending it here would turn -1 into 2047 and flush every result below 1
    wire signed [10:0] ey = $signed({1'b0, yy[30:23]}) + ni;
    wire [31:0] scaled = (yy[30:23] == 8'd0 || ey <= 11'sd0)  ? 32'd0
                       : (ey >= 11'sd255)                     ? {yy[31], MAXF[30:0]}
                       : {yy[31], ey[7:0], yy[22:0]};

    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            st <= S_IDLE;
        end else begin
            case (st)
                S_IDLE: if (start) begin
                    xr <= x;
                    st <= S_L2E;
                end
                S_L2E: begin t <= mul; st <= S_SUM; end
                S_SUM: begin t <= add; st <= S_TRUNC; end
                S_TRUNC: begin trunc_f <= trunc_w; frac_nz <= frac_w; st <= S_FLOOR; end
                S_FLOOR: begin nf <= (t[31] && frac_nz) ? add : trunc_f; st <= S_C1; end
                S_C1: begin t <= mul; ni <= f2i(nf); st <= S_R1; end
                S_R1: begin r <= add; st <= S_C2; end
                S_C2: begin t <= mul; st <= S_R2; end
                S_R2: begin r <= add; st <= S_Z; end
                S_Z:  begin z <= mul; yy <= P0; st <= S_H0; end
                S_H0: begin t <= mul; st <= S_H1; end
                S_H1: begin yy <= add; st <= S_H2; end
                S_H2: begin t <= mul; st <= S_H3; end
                S_H3: begin yy <= add; st <= S_H4; end
                S_H4: begin t <= mul; st <= S_H5; end
                S_H5: begin yy <= add; st <= S_H6; end
                S_H6: begin t <= mul; st <= S_H7; end
                S_H7: begin yy <= add; st <= S_H8; end
                S_H8: begin t <= mul; st <= S_H9; end
                S_H9: begin yy <= add; st <= S_H10; end
                S_H10: begin t <= mul; st <= S_H11; end
                S_H11: begin t <= add; st <= S_MZ; end
                S_MZ: begin yy <= add; st <= S_AR; end
                S_AR: begin y <= (~xr[31] && xr[30:0] > HI_MAG) ? MAXF
                              :  (xr[31] && xr[30:0] > LO_MAG) ? 32'd0 : scaled;
                            valid <= 1'b1; st <= S_IDLE; end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
