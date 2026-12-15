// Applies silu_mul to every (g, u) pair in two files and writes one result per line.
//   vvp tb.vvp +g=g.hex +u=u.hex +n=<count> +y=y.hex
`timescale 1ns / 1ps
module tb_silu_mul;
    reg clk = 0, rst = 1, start = 0;
    reg [31:0] g_in = 0, u_in = 0;
    wire [31:0] y;
    wire done;

    silu_mul dut (.clk(clk), .rst(rst), .start(start), .g(g_in), .u(u_in), .y(y), .done(done));
    always #5 clk = ~clk;

    reg [31:0] gv [0:4095], uv [0:4095];
    reg [1023:0] gf, uf, yf;
    integer i, n, f;

    initial begin
        if (!$value$plusargs("g=%s", gf)) gf = "g.hex";
        if (!$value$plusargs("u=%s", uf)) uf = "u.hex";
        if (!$value$plusargs("y=%s", yf)) yf = "y.hex";
        if (!$value$plusargs("n=%d", n)) n = 1;
        $readmemh(gf, gv);
        $readmemh(uf, uv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        f = $fopen(yf, "w");
        for (i = 0; i < n; i = i + 1) begin
            start = 1; g_in = gv[i]; u_in = uv[i];
            @(negedge clk);
            start = 0;
            while (!done) @(negedge clk);
            $fdisplay(f, "%08x", y);
        end
        $fclose(f);
        $display("silu_mul: %0d results", n);
        $finish;
    end
endmodule
