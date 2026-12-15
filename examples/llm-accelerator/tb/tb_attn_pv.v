// Loads T probabilities, streams T x 16 values dim-major, writes the 16 outputs as hex.
//   vvp tb.vvp +p=probs.hex +v=values.hex +n=<T> +o=out.hex
`timescale 1ns / 1ps
module tb_attn_pv;
    reg clk = 0, rst = 1, start = 0;
    reg p_we = 0, v_valid = 0;
    reg [2:0] p_addr = 0;
    reg [31:0] p_data = 0, v_data = 0;
    reg [4:0] n_keys = 0;
    wire o_we, done;
    wire [3:0] o_addr;
    wire [31:0] o_data;

    attn_pv dut (
        .clk(clk), .rst(rst), .start(start),
        .p_we(p_we), .p_addr(p_addr), .p_data(p_data),
        .n_keys(n_keys), .v_valid(v_valid), .v_data(v_data),
        .o_we(o_we), .o_addr(o_addr), .o_data(o_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] pv [0:7];
    reg [31:0] vv [0:127];
    reg [1023:0] pf, vf, of_;
    integer i, n, got, cyc, f;

    initial begin
        if (!$value$plusargs("p=%s", pf)) pf = "p.hex";
        if (!$value$plusargs("v=%s", vf)) vf = "v.hex";
        if (!$value$plusargs("o=%s", of_)) of_ = "o.hex";
        if (!$value$plusargs("n=%d", n)) n = 1;
        $readmemh(pf, pv);
        $readmemh(vf, vv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < n; i = i + 1) begin
            p_we = 1; p_addr = i[2:0]; p_data = pv[i];
            @(negedge clk);
        end
        p_we = 0;

        start = 1; n_keys = n[4:0];
        @(negedge clk);
        start = 0;

        f = $fopen(of_, "w");
        got = 0;
        cyc = 0;
        i = 0;
        while (got < 16 && cyc < 5000) begin
            @(negedge clk);
            cyc = cyc + 1;
            // keep one value in flight: assert valid with the next value while the unit is in MUL
            if (dut.st == 2'd1 && i < n * 16) begin
                v_valid = 1; v_data = vv[i];
                i = i + 1;
            end else begin
                v_valid = 0;
            end
            if (o_we) begin
                $fdisplay(f, "%08x", o_data);
                got = got + 1;
            end
        end
        $fclose(f);
        $display("attn_pv: %0d of 16 outputs in %0d cycles", got, cyc);
        $finish;
    end
endmodule
