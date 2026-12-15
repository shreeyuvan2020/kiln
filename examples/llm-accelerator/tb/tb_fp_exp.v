// Applies fp_exp to every value in a file and writes one result per line.
//   vvp tb.vvp +x=x.hex +n=<count> +y=y.hex
`timescale 1ns / 1ps
module tb_fp_exp;
    reg clk = 0, rst = 1, start = 0;
    reg [31:0] x_in = 0;
    wire [31:0] y;
    wire valid;

    fp_exp dut (.clk(clk), .rst(rst), .start(start), .x(x_in), .y(y), .valid(valid));
    always #5 clk = ~clk;

    reg [31:0] xs [0:8191];
    reg [1023:0] xf, yf;
    integer i, n, f;

    initial begin
        if (!$value$plusargs("x=%s", xf)) xf = "x.hex";
        if (!$value$plusargs("y=%s", yf)) yf = "y.hex";
        if (!$value$plusargs("n=%d", n)) n = 1;
        $readmemh(xf, xs);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        f = $fopen(yf, "w");
        for (i = 0; i < n; i = i + 1) begin
            start = 1; x_in = xs[i];
            @(negedge clk);
            start = 0;
            while (!valid) @(negedge clk);
            $fdisplay(f, "%08x", y);
        end
        $fclose(f);
        $display("fp_exp: %0d results", n);
        $finish;
    end
endmodule
