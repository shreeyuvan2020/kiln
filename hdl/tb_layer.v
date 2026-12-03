// Testbenches for layer_blocks.v, driven by tests/layer_vectors.py (one top module per block, chosen
// with iverilog -s). Each reads +IN=<hex words, one per line> and writes +OUT=<hex words>.
//   tb_rope     IN: x0 x1 cos sin per case              (+N=cases)          OUT: y0 y1 per case
//   tb_silu     IN: g u per case                        (+N=cases)          OUT: y per case
//   tb_dot8     IN: M, total_len, M lengths, all a, all b   (+GAP=% of idle cycles)  OUT: one y per vector
//   tb_rmsnorm  IN: M, K weights, then M vectors of K   (parameters K, AW, KF, EPSF)   OUT: M*K values
//   tb_softmax  IN: M, M lengths, all scores            OUT: sum(lengths) values
`timescale 1ns/1ps

module tb_rope;
    parameter MAXW = 1 << 18;
    reg clk = 0;
    always #2 clk = ~clk;
    reg [31:0] inm [0:MAXW-1];
    reg [31:0] outm [0:MAXW-1];
    reg [8*512-1:0] fn;
    integer n, i, fo, cyc;
    reg [31:0] x0 = 0, x1 = 0, c = 0, s = 0;
    reg [17:0] tg = 0;
    wire [31:0] y0, y1;
    wire [17:0] tgo;
    rope_pair #(.TW(18)) dut (clk, x0, x1, c, s, tg, y0, y1, tgo);

    always @(posedge clk) if (tgo[17]) begin
        outm[2*tgo[16:0]]     <= y0;
        outm[2*tgo[16:0] + 1] <= y1;
    end

    initial begin
        if (!$value$plusargs("N=%d", n)) n = 0;
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        $readmemh(fn, inm);
        for (i = 0; i < n; i = i + 1) begin
            @(negedge clk);
            x0 = inm[4*i]; x1 = inm[4*i+1]; c = inm[4*i+2]; s = inm[4*i+3]; tg = {1'b1, i[16:0]};
        end
        @(negedge clk); tg = 0;
        for (cyc = 0; cyc < 40; cyc = cyc + 1) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < 2*n; i = i + 1) $fwrite(fo, "%08h\n", outm[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule

module tb_silu;
    parameter MAXW = 1 << 18;
    reg clk = 0;
    always #2 clk = ~clk;
    reg [31:0] inm [0:MAXW-1];
    reg [31:0] outm [0:MAXW-1];
    reg [8*512-1:0] fn;
    integer n, i, fo, cyc;
    reg [31:0] g = 0, u = 0;
    reg [17:0] tg = 0;
    wire [31:0] y;
    wire [17:0] tgo;
    silu_mul #(.TW(18)) dut (clk, g, u, tg, y, tgo);

    always @(posedge clk) if (tgo[17]) outm[tgo[16:0]] <= y;

    initial begin
        if (!$value$plusargs("N=%d", n)) n = 0;
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        $readmemh(fn, inm);
        for (i = 0; i < n; i = i + 1) begin
            @(negedge clk);
            g = inm[2*i]; u = inm[2*i+1]; tg = {1'b1, i[16:0]};
        end
        @(negedge clk); tg = 0;
        for (cyc = 0; cyc < 160; cyc = cyc + 1) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < n; i = i + 1) $fwrite(fo, "%08h\n", outm[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule

module tb_dot8;
    parameter MAXW = 1 << 18;
    reg clk = 0;
    always #2 clk = ~clk;
    reg [31:0] inm [0:MAXW-1];
    reg [31:0] outm [0:MAXW-1];
    reg [8*512-1:0] fn;
    integer M, tot, base, vi, len, j, off, nout = 0, gap, cyc, fo, i, k;
    reg v = 0, first = 0, last = 0;
    reg [31:0] a = 0, b = 0;
    wire yv;
    wire [31:0] y;
    dot8_acc dut (clk, v, first, last, a, b, yv, y);

    always @(posedge clk) if (yv) begin
        outm[nout] = y;
        nout = nout + 1;
    end

    initial begin
        if (!$value$plusargs("GAP=%d", gap)) gap = 0;
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        $readmemh(fn, inm);
        M = inm[0]; tot = inm[1]; base = 2 + M; off = 0;
        for (vi = 0; vi < M; vi = vi + 1) begin
            len = inm[2 + vi];
            for (j = 0; j < len; j = j + 1) begin
                @(negedge clk);
                if (gap > 0 && (($random & 32'h7fffffff) % 100) < gap) begin
                    v = 0; first = 0; last = 0;
                    k = 1 + (($random & 32'h7fffffff) % 3);
                    repeat (k) @(negedge clk);
                end
                v = 1; first = (j == 0); last = (j == len - 1);
                a = inm[base + off + j]; b = inm[base + tot + off + j];
            end
            off = off + len;
        end
        @(negedge clk); v = 0; first = 0; last = 0;
        for (cyc = 0; cyc < 60; cyc = cyc + 1) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < nout; i = i + 1) $fwrite(fo, "%08h\n", outm[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule

module tb_rmsnorm;
    parameter MAXW = 1 << 18;
    parameter K = 256, AW = 8, KF = 32'h43800000, EPSF = 32'h3727C5AC;
    reg clk = 0;
    always #2 clk = ~clk;
    reg [31:0] inm [0:MAXW-1];
    reg [31:0] outm [0:MAXW-1];
    reg [8*512-1:0] fn;
    integer M, vi, j, nout = 0, cyc, fo, i;
    reg rst = 1, w_we = 0, x_valid = 0, x_last = 0;
    reg [AW-1:0] w_addr = 0;
    reg [31:0] w_data = 0, x_data = 0;
    wire idle, y_valid, y_last;
    wire [31:0] y;
    rmsnorm #(.MAX_K(K), .AW(AW), .K_F(KF), .EPS_F(EPSF)) dut
        (clk, rst, w_we, w_addr, w_data, x_valid, x_last, x_data, idle, y_valid, y_last, y);

    always @(posedge clk) if (y_valid) begin
        outm[nout] = y;
        nout = nout + 1;
    end

    initial begin
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        $readmemh(fn, inm);
        M = inm[0];
        repeat (3) @(negedge clk);
        rst = 0;
        for (j = 0; j < K; j = j + 1) begin
            @(negedge clk);
            w_we = 1; w_addr = j; w_data = inm[1 + j];
        end
        @(negedge clk); w_we = 0;
        for (vi = 0; vi < M; vi = vi + 1) begin
            while (!idle) @(negedge clk);
            for (j = 0; j < K; j = j + 1) begin
                x_valid = 1; x_last = (j == K - 1); x_data = inm[1 + K + vi*K + j];
                @(negedge clk);
            end
            x_valid = 0; x_last = 0;
        end
        cyc = 0;
        while (nout < M*K && cyc < 20000) begin @(negedge clk); cyc = cyc + 1; end
        repeat (5) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < nout; i = i + 1) $fwrite(fo, "%08h\n", outm[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule

module tb_softmax;
    parameter MAXW = 1 << 18;
    parameter MAXN = 256, AW = 8;
    reg clk = 0;
    always #2 clk = ~clk;
    reg [31:0] inm [0:MAXW-1];
    reg [31:0] outm [0:MAXW-1];
    reg [8*512-1:0] fn;
    integer M, tot, vi, j, len, off, nout = 0, cyc, fo, i;
    reg rst = 1, s_valid = 0, s_last = 0;
    reg [31:0] s_data = 0;
    wire idle, p_valid, p_last;
    wire [31:0] p;
    softmax #(.MAX_N(MAXN), .AW(AW)) dut (clk, rst, s_valid, s_last, s_data, idle, p_valid, p_last, p);

    always @(posedge clk) if (p_valid) begin
        outm[nout] = p;
        nout = nout + 1;
    end

    initial begin
        if (!$value$plusargs("IN=%s", fn)) begin $display("FAIL: no +IN"); $finish; end
        $readmemh(fn, inm);
        M = inm[0]; tot = 0; off = 1 + M;
        for (vi = 0; vi < M; vi = vi + 1) tot = tot + inm[1 + vi];
        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);
        off = 1 + M;
        for (vi = 0; vi < M; vi = vi + 1) begin
            len = inm[1 + vi];
            while (!idle) @(negedge clk);
            for (j = 0; j < len; j = j + 1) begin
                s_valid = 1; s_last = (j == len - 1); s_data = inm[off + j];
                @(negedge clk);
            end
            s_valid = 0; s_last = 0;
            off = off + len;
        end
        cyc = 0;
        while (nout < tot && cyc < 50000) begin @(negedge clk); cyc = cyc + 1; end
        repeat (5) @(negedge clk);
        if (!$value$plusargs("OUT=%s", fn)) begin $display("FAIL: no +OUT"); $finish; end
        fo = $fopen(fn, "w");
        for (i = 0; i < nout; i = i + 1) $fwrite(fo, "%08h\n", outm[i]);
        $fclose(fo);
        $display("DONE");
        $finish;
    end
endmodule
