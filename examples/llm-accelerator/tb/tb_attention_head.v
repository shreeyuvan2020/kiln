// One attention head: loads q (16 values), the scale and the key count, streams k rows then v (dim-major),
// and writes the 16 outputs.
//   vvp tb.vvp +q=q.hex +k=k.hex +v=v.hex +s=scale.hex +n=<keys> +o=out.hex
`timescale 1ns / 1ps
module tb_attention_head;
    reg clk = 0, rst = 1, start = 0;
    reg q_we = 0, sc_we = 0;
    reg [3:0] q_addr = 0;
    reg [31:0] q_data = 0, sc_data = 0;
    reg [4:0] n_keys = 0;
    wire req, o_we, done;
    wire [3:0] o_addr;
    wire [31:0] o_data;
    reg [31:0] data = 0;

    attention_head dut (
        .clk(clk), .rst(rst), .start(start),
        .q_we(q_we), .q_addr(q_addr), .q_data(q_data),
        .sc_we(sc_we), .sc_data(sc_data), .n_keys(n_keys),
        .req(req), .data(data),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] qv [0:15], kv [0:127], vv [0:127], scv [0:0];
    reg [31:0] stream [0:255];
    reg [1023:0] qf, kf, vf, sf, of_;
    integer i, n, idx, got, cyc, f;

    always @* data = stream[idx];

    // a value is consumed on the clock edge where the sub-unit asks for it: advance after that
    // edge, not before it, or every value shifts by one and the last key reads the first value row
    always @(posedge clk) begin
        if ((dut.u_score.want && req) || (dut.u_pv.want && req)) idx <= idx + 1;
    end

    initial begin
        if (!$value$plusargs("q=%s", qf)) qf = "q.hex";
        if (!$value$plusargs("k=%s", kf)) kf = "k.hex";
        if (!$value$plusargs("v=%s", vf)) vf = "v.hex";
        if (!$value$plusargs("s=%s", sf)) sf = "s.hex";
        if (!$value$plusargs("o=%s", of_)) of_ = "o.hex";
        if (!$value$plusargs("n=%d", n)) n = 1;
        $readmemh(qf, qv);
        $readmemh(kf, kv);
        $readmemh(vf, vv);
        $readmemh(sf, scv);

        // k rows first (key-major), then v (dimension-major)
        for (i = 0; i < n * 16; i = i + 1) stream[i] = kv[i];
        for (i = 0; i < 16; i = i + 1)
            for (f = 0; f < n; f = f + 1) stream[n * 16 + i * n + f] = vv[f * 16 + i];

        repeat (3) @(negedge clk);
        rst = 0;
        idx = 0;
        @(negedge clk);

        for (i = 0; i < 16; i = i + 1) begin
            q_we = 1; q_addr = i[3:0]; q_data = qv[i];
            @(negedge clk);
        end
        q_we = 0;
        sc_we = 1; sc_data = scv[0];
        @(negedge clk);
        sc_we = 0;

        start = 1; n_keys = n[4:0];
        @(negedge clk);
        start = 0;

        f = $fopen(of_, "w");
        got = 0;
        cyc = 0;
        while (got < 16 && cyc < 20000) begin
            @(negedge clk);
            cyc = cyc + 1;
            if (o_we) begin
                $fdisplay(f, "%08x", o_data);
                got = got + 1;
            end
        end
        $fclose(f);
        $display("attention_head: %0d of 16 outputs in %0d cycles", got, cyc);
        $finish;
    end
endmodule
