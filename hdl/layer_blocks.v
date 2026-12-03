// Transformer-layer blocks in hardware float32, bit-exact with vivado_llm.hwmath (see fp32.vh for the
// arithmetic). Built from fp_add_pipe / fp_mul_pipe / fp_div / fp_sqrt / fp_exp (fp32_units.v), so every
// block takes one input per cycle and runs at 250 MHz on UltraScale+. Inputs must be hardware floats
// (no inf/NaN, no subnormals, no -0): the outputs of other blocks always are.
//
// Block         Reference (hwmath)                         Latency (cycles)   Interface
// rope_pair     rope: one (x0, x1) pair with cos/sin       8                  streaming
// silu_mul      silu_mul: (g / (1 + exp(0 - g))) * u       115                streaming
// dot8_acc      dot8: 8 lane sums, then a fixed tree       21 after the last  streaming, any length >= 1
//                                                          element
// rmsnorm       rmsnorm: (x * 1/sqrt(dot8(x,x)/K+eps)) * w buffers one vector (see module)
// softmax       attention's softmax: exp(s - max) / dot8(e, 1)   buffers one vector (see module)
`timescale 1ns/1ps

// Rotate one pair: y0 = x0*c - x1*s, y1 = x0*s + x1*c. The caller supplies cos/sin (precomputed tables).
module rope_pair #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   x0, x1, c, s,
    input  wire [TW-1:0] tag_in,
    output wire [31:0]   y0, y1,
    output wire [TW-1:0] tag_out
);
    wire [31:0] x0c, x1s, x0s, x1c;
    fp_mul_pipe m0 (clk, x0, c, x0c);
    fp_mul_pipe m1 (clk, x1, s, x1s);
    fp_mul_pipe m2 (clk, x0, s, x0s);
    fp_mul_pipe m3 (clk, x1, c, x1c);
    fp_add_pipe a0 (clk, x0c, {~x1s[31], x1s[30:0]}, y0);   // x0*c - x1*s
    fp_add_pipe a1 (clk, x0s, x1c, y1);
    fp_delay #(TW, 8) dtag (clk, tag_in, tag_out);
endmodule

// y = (g / (1 + exp(0 - g))) * u: the SwiGLU activation. 115 cycles.
module silu_mul #(parameter TW = 1) (
    input  wire          clk,
    input  wire [31:0]   g, u,
    input  wire [TW-1:0] tag_in,
    output wire [31:0]   y,
    output wire [TW-1:0] tag_out
);
    wire [31:0] ng, e, d, g83, q;
    wire [32+TW-1:0] ut83, ut111;
    fp_add_pipe a0 (clk, 32'h0, {~g[31], g[30:0]}, ng);                         //   4: 0 - g
    fp_exp #(.TW(1)) ex (.clk(clk), .x(ng), .tag_in(1'b0), .y(e), .tag_out()); //  79
    fp_add_pipe a1 (clk, 32'h3F800000, e, d);                                   //  83: 1 + exp(-g) >= 1
    fp_delay #(32, 83) dg (clk, g, g83);
    fp_delay #(32 + TW, 83) du (clk, {u, tag_in}, ut83);
    fp_div #(.TW(32 + TW)) dv (.clk(clk), .a(g83), .b(d), .tag_in(ut83), .y(q), .tag_out(ut111)); // 111
    fp_mul_pipe mu (clk, q, ut111[32+TW-1:TW], y);                              // 115
    fp_delay #(TW, 4) dt (clk, ut111[TW-1:0], tag_out);
endmodule

// Streaming dot product sum(a[i]*b[i]) with the reference's summation order: element i goes into lane
// i % 8 (each lane starts at +0), then ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)).
//
// One (a, b) pair per cycle with v; `first` marks element 0 and `last` the final element of a vector
// (any length >= 1). Vectors may follow each other back to back and may have gaps between elements.
// y_valid pulses once per vector, 21 cycles after its last element, with the result in y.
//
// The adder takes 4 cycles but a lane is revisited only every 8 elements, so each lane accumulates
// without stalling.
module dot8_acc (
    input  wire        clk,
    input  wire        v, first, last,
    input  wire [31:0] a, b,
    output wire        y_valid,
    output wire [31:0] y
);
    wire [31:0] p;
    wire        v4, first4, last4;
    fp_mul_pipe mp (clk, a, b, p);
    fp_delay #(3, 4) dctl (clk, {v, first, last}, {v4, first4, last4});

    // lane accumulators: fin[lane] holds the latest sum of that lane
    reg  [2:0]  lane;
    reg         lt8;                                  // next element has index < 8: its lane starts from +0
    wire [2:0]  il = first4 ? 3'd0 : lane;
    wire        i8 = first4 ? 1'b1 : lt8;
    reg  [31:0] fin [0:7];
    wire [31:0] acc = i8 ? 32'h0 : fin[il];
    always @(posedge clk) if (v4) begin
        lane <= il + 3'd1;
        lt8  <= i8 & (il != 3'd7);
    end

    wire [31:0] sum;
    wire        sv, sl;
    wire [2:0]  sln;
    wire [3:0]  snl;                                  // lanes used by this vector: min(length, 8)
    fp_add_pipe ap (clk, p, acc, sum);
    fp_delay #(9, 4) dtag (clk, {v4, last4, il, i8 ? ({1'b0, il} + 4'd1) : 4'd8}, {sv, sl, sln, snl});

    // When the last element's sum lands, every other lane has already landed: snapshot all lanes
    // (lanes the vector never used read as +0). The next vector's first sum cannot land earlier.
    reg  [31:0] snap [0:7];
    reg         snap_v;
    integer     j;
    always @(posedge clk) begin
        snap_v <= 1'b0;
        if (sv) begin
            fin[sln] <= sum;
            if (sl) begin
                snap_v <= 1'b1;
                for (j = 0; j < 8; j = j + 1)
                    snap[j] <= (j >= snl) ? 32'h0 : (j == sln) ? sum : fin[j];
            end
        end
    end

    // fixed reduction tree, 3 levels x 4 cycles
    wire [31:0] l10, l11, l12, l13, l20, l21;
    fp_add_pipe t10 (clk, snap[0], snap[1], l10);
    fp_add_pipe t11 (clk, snap[2], snap[3], l11);
    fp_add_pipe t12 (clk, snap[4], snap[5], l12);
    fp_add_pipe t13 (clk, snap[6], snap[7], l13);
    fp_add_pipe t20 (clk, l10, l11, l20);
    fp_add_pipe t21 (clk, l12, l13, l21);
    fp_add_pipe t30 (clk, l20, l21, y);
    fp_delay #(1, 12) dv (clk, snap_v, y_valid);
endmodule

// y = (x * r) * w with r = 1 / sqrt(dot8(x, x) / K + eps), one vector of K elements at a time.
//
// Load the weights through w_we/w_addr/w_data while idle. Send x one element per cycle (x_valid, x_last
// on element K-1); they are stored, the sum of squares is accumulated, and once r is known (about 100
// cycles after x_last) the vector streams out, y_valid/y_last/y, one element per cycle. `idle` is high
// when a new vector (or weights) may be sent, which can be before the previous one has drained.
// K_F and EPS_F are the float32 bits of K and eps; MAX_K <= 2**AW is the longest vector.
module rmsnorm #(parameter MAX_K = 256, AW = 8, K_F = 32'h43800000, EPS_F = 32'h3727C5AC) (
    input  wire        clk, rst,
    input  wire        w_we,
    input  wire [AW-1:0] w_addr,
    input  wire [31:0] w_data,
    input  wire        x_valid, x_last,
    input  wire [31:0] x_data,
    output wire        idle,
    output wire        y_valid, y_last,
    output wire [31:0] y
);
    localparam S_IN = 2'd0, S_WAIT = 2'd1, S_OUT = 2'd2;
    reg [1:0]    state;
    reg [AW:0]   cnt, n, ra;
    reg [31:0]   xmem [0:MAX_K-1];
    reg [31:0]   wmem [0:MAX_K-1];
    reg [31:0]   xr1, xr2, wr1, wr2, r;
    assign idle = (state == S_IN);

    // sum of squares
    wire [31:0] ssq;
    wire        ssq_v;
    dot8_acc dot (clk, x_valid & idle, cnt == 0, x_last, x_data, x_data, ssq_v, ssq);

    // r = 1 / sqrt(ssq / K + eps)
    wire [31:0] mean, ms, sq, rr;
    wire        mv, msv, sqv, rv;
    fp_div  #(.TW(1)) d1 (.clk(clk), .a(ssq), .b(K_F), .tag_in(ssq_v), .y(mean), .tag_out(mv));
    fp_add_pipe       a1 (clk, mean, EPS_F, ms);
    fp_delay #(1, 4)  dm (clk, mv, msv);
    fp_sqrt #(.TW(1)) s1 (.clk(clk), .a(ms), .tag_in(msv), .y(sq), .tag_out(sqv));
    fp_div  #(.TW(1)) d2 (.clk(clk), .a(32'h3F800000), .b(sq), .tag_in(sqv), .y(rr), .tag_out(rv));

    always @(posedge clk) begin
        if (w_we) wmem[w_addr] <= w_data;
        if (x_valid && idle) xmem[cnt[AW-1:0]] <= x_data;
        xr1 <= xmem[ra[AW-1:0]];  xr2 <= xr1;            // read, then the RAM's output register
        wr1 <= wmem[ra[AW-1:0]];  wr2 <= wr1;
        if (rst) begin
            state <= S_IN;
            cnt   <= 0;
        end else case (state)
            S_IN: if (x_valid) begin
                if (x_last) begin n <= cnt + 1'b1; cnt <= 0; state <= S_WAIT; end
                else cnt <= cnt + 1'b1;
            end
            S_WAIT: if (rv) begin r <= rr; ra <= 0; state <= S_OUT; end
            S_OUT: begin
                ra <= ra + 1'b1;
                if (ra == n - 1'b1) state <= S_IN;
            end
            default: state <= S_IN;
        endcase
    end

    // output pass: read x[ra], w[ra] (2 cycles), x * r (4), * w (4)
    wire [31:0] xm, wd;
    fp_mul_pipe m1 (clk, xr2, r, xm);
    fp_delay #(32, 4) dw (clk, wr2, wd);
    fp_mul_pipe m2 (clk, xm, wd, y);
    fp_delay #(2, 10) dctl (clk, {state == S_OUT, state == S_OUT && ra == n - 1'b1}, {y_valid, y_last});
endmodule

// p = exp(s - max(s)) / dot8(exp(s - max(s)), 1), one vector of n <= MAX_N scores at a time (n is
// whatever is sent, so a causal row is just the scores of the visible keys).
//
// Send s one element per cycle (s_valid, s_last on the final one) while idle. Pass 1 stores s and tracks
// the maximum, pass 2 computes e = exp(s - max) and its sum, pass 3 divides; p_valid/p_last/p then
// stream out one element per cycle. `idle` is high once pass 3 has read the last element, so the next
// vector can be sent while the previous one is still draining the divider. MAX_N <= 2**AW.
module softmax #(parameter MAX_N = 256, AW = 8) (
    input  wire        clk, rst,
    input  wire        s_valid, s_last,
    input  wire [31:0] s_data,
    output wire        idle,
    output wire        p_valid, p_last,
    output wire [31:0] p
);
    `include "fp32.vh"
    localparam S_IN = 2'd0, S_E = 2'd1, S_W = 2'd2, S_P = 2'd3;
    reg [1:0]   state;
    reg [AW:0]  cnt, n, ra;
    reg [31:0]  smem [0:MAX_N-1];
    reg [31:0]  emem [0:MAX_N-1];
    reg [31:0]  mx, sr1, sr2, er1, er2, sum;
    assign idle = (state == S_IN);

    wire iv_e  = (state == S_E);
    wire iv_p  = (state == S_P);
    wire ifirst = (ra == 0);
    wire ilast  = (ra == n - 1'b1);

    // pass 2: s - max, then exp; the flags travel with the data: {valid, first, last, index}
    wire [31:0] d, ey;
    wire [AW+2:0] etag_in, etag;
    wire        ev = etag[AW+2], ef = etag[AW+1], el = etag[AW];
    wire [AW-1:0] eidx = etag[AW-1:0];
    fp_delay #(AW + 3, 6) dtg (clk, {iv_e, ifirst, ilast, ra[AW-1:0]}, etag_in);
    fp_add_pipe sb (clk, sr2, {~mx[31], mx[30:0]}, d);
    fp_exp #(.TW(AW + 3)) ex (.clk(clk), .x(d), .tag_in(etag_in), .y(ey), .tag_out(etag));

    // sum of e
    wire [31:0] tot;
    wire        tot_v;
    dot8_acc dot (clk, ev, ef, el, ey, 32'h3F800000, tot_v, tot);

    // pass 3: e / sum
    wire [1:0] ptag_in;
    fp_delay #(2, 2) dpt (clk, {iv_p, ilast}, ptag_in);
    wire [1:0] ptag;
    fp_div #(.TW(2)) dv (.clk(clk), .a(er2), .b(sum), .tag_in(ptag_in), .y(p), .tag_out(ptag));
    assign p_valid = ptag[1];
    assign p_last  = ptag[0];

    always @(posedge clk) begin
        if (s_valid && idle) smem[cnt[AW-1:0]] <= s_data;
        if (ev) emem[eidx] <= ey;
        sr1 <= smem[ra[AW-1:0]];  sr2 <= sr1;
        er1 <= emem[ra[AW-1:0]];  er2 <= er1;
        if (rst) begin
            state <= S_IN;
            cnt   <= 0;
        end else case (state)
            S_IN: if (s_valid) begin
                if (cnt == 0 || fp_gt(s_data, mx)) mx <= s_data;
                if (s_last) begin n <= cnt + 1'b1; cnt <= 0; ra <= 0; state <= S_E; end
                else cnt <= cnt + 1'b1;
            end
            S_E: begin
                ra <= ra + 1'b1;
                if (ilast) state <= S_W;
            end
            S_W: if (tot_v) begin sum <= tot; ra <= 0; state <= S_P; end
            S_P: begin
                ra <= ra + 1'b1;
                if (ilast) state <= S_IN;
            end
        endcase
    end
endmodule
