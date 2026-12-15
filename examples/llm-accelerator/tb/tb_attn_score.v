// Loads q (16 values) and the scale, streams k (16 values), writes the score.
//   vvp tb.vvp +q=q.hex +k=k.hex +s=scale.hex +o=out.hex
`timescale 1ns / 1ps
module tb_attn_score;
    reg clk = 0, rst = 1, start = 0;
    reg q_we = 0, sc_we = 0, k_valid = 0;
    reg [3:0] q_addr = 0;
    reg [31:0] q_data = 0, sc_data = 0, k_data = 0;
    wire score_we, done;
    wire [31:0] score;

    attn_score dut (
        .clk(clk), .rst(rst), .start(start),
        .q_we(q_we), .q_addr(q_addr), .q_data(q_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .k_valid(k_valid), .k_data(k_data),
        .score_we(score_we), .score(score), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] qv [0:15], kv [0:15];
    reg [31:0] scv [0:0];
    reg [1023:0] qf, kf, sf, of_;
    integer i, got, cyc, f;

    initial begin
        if (!$value$plusargs("q=%s", qf)) qf = "q.hex";
        if (!$value$plusargs("k=%s", kf)) kf = "k.hex";
        if (!$value$plusargs("s=%s", sf)) sf = "s.hex";
        if (!$value$plusargs("o=%s", of_)) of_ = "o.hex";
        $readmemh(qf, qv);
        $readmemh(kf, kv);
        $readmemh(sf, scv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < 16; i = i + 1) begin
            q_we = 1; q_addr = i[3:0]; q_data = qv[i];
            @(negedge clk);
        end
        q_we = 0;
        sc_we = 1; sc_data = scv[0];
        @(negedge clk);
        sc_we = 0;

        start = 1;
        @(negedge clk);
        start = 0;

        f = $fopen(of_, "w");
        got = 0;
        cyc = 0;
        i = 0;
        while (got < 1 && cyc < 2000) begin
            @(negedge clk);
            cyc = cyc + 1;
            if (dut.st == 3'd1 && i < 16) begin
                k_valid = 1; k_data = kv[i];
                i = i + 1;
            end else begin
                k_valid = 0;
            end
            if (score_we) begin
                $fdisplay(f, "%08x", score);
                got = got + 1;
            end
        end
        $fclose(f);
        $display("attn_score: %0d outputs in %0d cycles", got, cyc);
        $finish;
    end
endmodule
