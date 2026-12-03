// Checks fp32.vh functions and fp32_units.v against vivado_llm.hwmath.
// +IN=<file>: one line per case, "op a b" in hex (op: 0 add, 1 sub, 2 mul, 3 gt, 4 f2h, 5 rint,
// 6 floor, 7 div, 8 sqrt, 9 exp). +N=<cases>. +OUT=<file>: one 32-bit hex result per case.
`timescale 1ns/1ps
module tb_fp32;
    `include "fp32.vh"
    parameter MAXN = 1 << 17;
    reg clk = 0;
    always #2 clk = ~clk;

    reg [3:0]  op [0:MAXN-1];
    reg [31:0] av [0:MAXN-1], bv [0:MAXN-1], res [0:MAXN-1];
    reg [8*512-1:0] fn;
    integer n, i, fd, fo, got, cyc;

    reg  [31:0] ua = 0, ub = 0;
    reg  [16:0] utag = 0;
    reg         uval = 0;
    wire [31:0] dy, sy, ey;
    wire [17:0] dt, stt, et;
    fp_div  #(.TW(18)) u_div  (.clk(clk), .a(ua), .b(ub), .tag_in({uval & (op[utag] == 7), utag}), .y(dy), .tag_out(dt));
    fp_sqrt #(.TW(18)) u_sqrt (.clk(clk), .a(ua), .tag_in({uval & (op[utag] == 8), utag}), .y(sy), .tag_out(stt));
    fp_exp  #(.TW(18)) u_exp  (.clk(clk), .x(ua), .tag_in({uval & (op[utag] == 9), utag}), .y(ey), .tag_out(et));

    always @(posedge clk) begin
        if (dt[17])  res[dt[16:0]]  <= dy;
        if (stt[17]) res[stt[16:0]] <= sy;
        if (et[17])  res[et[16:0]]  <= ey;
    end

    initial begin
        if (!$value$plusargs("N=%d", n)) n = 0;
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        fd = $fopen(fn, "r");
        for (i = 0; i < n; i = i + 1) got = $fscanf(fd, "%h %h %h\n", op[i], av[i], bv[i]);
        $fclose(fd);
        for (i = 0; i < n; i = i + 1)
            case (op[i])
                0: res[i] = fp_add(av[i], bv[i]);
                1: res[i] = fp_sub(av[i], bv[i]);
                2: res[i] = fp_mul(av[i], bv[i]);
                3: res[i] = fp_gt(av[i], bv[i]);
                4: res[i] = {16'h0, fp_f2h(av[i])};
                5: res[i] = {{22{1'b0}}, fp_rint(av[i])} & 32'h3FF;
                6: res[i] = {16'h0, fp_floor(av[i])};
                default: res[i] = 32'hDEADBEEF;
            endcase
        for (i = 0; i < n; i = i + 1) begin            // stream units: one case per cycle
            @(negedge clk);
            ua = av[i]; ub = bv[i]; utag = i; uval = 1;
        end
        @(negedge clk); uval = 0;
        for (cyc = 0; cyc < 100; cyc = cyc + 1) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < n; i = i + 1) $fwrite(fo, "%08h\n", res[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule
