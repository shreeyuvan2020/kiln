// IEEE-754 binary32 division for the accelerator, round to nearest even, in kiln's hardware float32
// convention (src/kiln/hwmath.py): a subnormal operand reads as zero, a result below 2^-126 is +0,
// overflow saturates to +-FLT_MAX, every zero is +0. Inputs are never inf or NaN; x/0 is undefined and
// returns +0 like 0/x.
//
// One division at a time: pulse `start` with the operands, wait for `done`, read `y` (the result is
// held until the next `start`).
//
//   0 idle -> 1 setup -> 2 first quotient bit -> 3..29 twenty-seven restoring steps -> 30 round
//
// The mantissas ma, mb are in [1,2), so ma/mb is in (1/2, 2) and
//     q = floor(ma * 2^27 / mb)
// is in (2^26, 2^28). The first quotient bit needs no doubling (q[27] = 1 when ma >= mb); the 27
// doubling steps then produce the remaining bits, so q is 28 bits. With e = ea - eb + 127:
//   q in [2^27, 2^28)  ->  value in [2^(e-127), 2^(e-126)), biased exponent e
//   q in [2^26, 2^27)  ->  value in [2^(e-128), 2^(e-127)), biased exponent e - 1
// so the kept 24 bits are q[27:4] with guard q[3] when q[27] is set, else q[26:3] with guard q[2]; the
// sticky bit is the rest of q ORed with the final remainder. A carry out of the rounded mantissa adds
// one to the exponent and leaves a zero mantissa. Underflow is tested before overflow: a negative
// exponent must not reach the unsigned >= 255 comparison.
module fp_div (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [31:0] a,
    input  wire [31:0] b,
    output reg         done,
    output reg  [31:0] y
);
    localparam [31:0] MAXF = 32'h7f7fffff;

    reg  [4:0]  state;
    reg  [23:0] div;                    // divisor mantissa
    reg  [24:0] rem;                    // running remainder, always < div
    reg  [27:0] q;                      // quotient
    reg  signed [11:0] e;               // ea - eb + 127
    reg         sgn, zero;

    // the two forms of one restoring step
    wire        ge0 = (rem >= {1'b0, div});                  // first bit: no doubling
    wire [25:0] sb0 = {1'b0, rem} - {2'b00, div};
    wire [25:0] dbl = {1'b0, rem} * 2;                       // rem < div < 2^24, so dbl < 2^25
    wire        ge  = (dbl >= {2'b00, div});
    wire [25:0] sb  = dbl - {2'b00, div};

    // rounding, from the finished quotient and remainder
    wire        hi   = q[27];
    wire [23:0] m24  = hi ? q[27:4] : q[26:3];
    wire        grd  = hi ? q[3] : q[2];
    wire        sty  = (hi ? (|q[2:0]) : (|q[1:0])) | (|rem);
    wire [24:0] qq   = {1'b0, m24} + (grd & (sty | m24[0]));
    wire signed [12:0] ex = {e[11], e} - 13'sd1 + {12'd0, hi} + {12'd0, qq[24]};
    wire [22:0] mf   = qq[22:0] & {23{~qq[24]}};

    always @(posedge clk) begin
        if (rst) begin
            state <= 5'd0;
            done  <= 1'b0;
            y     <= 32'd0;
            rem   <= 25'd0;
            q     <= 28'd0;
        end else begin
            done <= 1'b0;
            case (state)
                5'd0: begin
                    if (start) begin
                        div   <= {1'b1, b[22:0]};
                        rem   <= {1'b0, 1'b1, a[22:0]};
                        q     <= 28'd0;
                        e     <= {2'b00, a[30:23]} - {2'b00, b[30:23]} + 12'sd127;
                        sgn   <= a[31] ^ b[31];
                        zero  <= (a[30:23] == 0) | (b[30:23] == 0);
                        state <= 5'd1;
                    end
                end
                5'd1: state <= 5'd2;                        // div and rem are loaded
                5'd2: begin
                    if (ge0) begin
                        q   <= 28'd1;                       // q[0] first: the shifts carry it to q[27]
                        rem <= sb0[24:0];
                    end else begin
                        q   <= 28'd0;
                        rem <= rem;
                    end
                    state <= 5'd3;
                end
                5'd3, 5'd4, 5'd5, 5'd6, 5'd7, 5'd8, 5'd9, 5'd10, 5'd11, 5'd12, 5'd13,
                5'd14, 5'd15, 5'd16, 5'd17, 5'd18, 5'd19, 5'd20, 5'd21, 5'd22, 5'd23, 5'd24,
                5'd25, 5'd26, 5'd27, 5'd28, 5'd29: begin
                    q     <= {q[26:0], ge};
                    rem   <= ge ? sb[24:0] : dbl[24:0];
                    state <= state + 5'd1;
                end
                default: begin                              // 30: round
                    if (zero || ex < 0 || ex == 13'd0)
                        y <= 32'd0;                         // zero operand, or below 2^-126
                    else if (ex >= 13'd255)
                        y <= {sgn, MAXF[30:0]};
                    else
                        y <= {sgn, ex[7:0], mf};
                    done  <= 1'b1;
                    state <= 5'd0;
                end
            endcase
        end
    end
endmodule
