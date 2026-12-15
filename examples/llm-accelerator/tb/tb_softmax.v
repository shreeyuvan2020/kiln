// Loads n scores, runs softmax once, writes the n probabilities as hex.
//   vvp tb.vvp +s=scores.hex +n=<count> +p=probs.hex
`timescale 1ns / 1ps
module tb_softmax;
    reg clk = 0, rst = 1, start = 0;
    reg s_we = 0, n_we = 0;
    reg [3:0] s_addr = 0;
    reg [31:0] s_data = 0;
    reg [4:0] n_data = 0;
    wire p_we, done;
    wire [3:0] p_addr;
    wire [31:0] p_data;

    softmax dut (
        .clk(clk), .rst(rst), .start(start),
        .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
        .n_we(n_we), .n_data(n_data),
        .p_we(p_we), .p_addr(p_addr), .p_data(p_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] sc [0:15];
    reg [1023:0] sf, pf;
    integer i, n, got, cyc, f;

    initial begin
        if (!$value$plusargs("s=%s", sf)) sf = "s.hex";
        if (!$value$plusargs("p=%s", pf)) pf = "p.hex";
        if (!$value$plusargs("n=%d", n)) n = 1;
        $readmemh(sf, sc);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < n; i = i + 1) begin
            s_we = 1; s_addr = i[3:0]; s_data = sc[i];
            @(negedge clk);
        end
        s_we = 0;
        n_we = 1; n_data = n[4:0];
        @(negedge clk);
        n_we = 0;

        start = 1;
        @(negedge clk);
        start = 0;

        f = $fopen(pf, "w");
        got = 0;
        cyc = 0;
        while (got < n && cyc < 20000) begin
            @(negedge clk);
            cyc = cyc + 1;
            if (p_we) begin
                $fdisplay(f, "%08x", p_data);
                got = got + 1;
            end
        end
        $fclose(f);
        $display("softmax: %0d of %0d outputs in %0d cycles", got, n, cyc);
        $finish;
    end
endmodule
