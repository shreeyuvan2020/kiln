`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, valid_in = 0; reg signed [15:0] a = 0, b = 0; wire signed [39:0] acc; integer errors = 0;
    mac16 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .acc(acc));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk); rst = 0;
        @(negedge clk); valid_in = 1; a = 16'sd300; b = -16'sd200;
        @(negedge clk); a = 16'sd1000; b = 16'sd1000;
        @(negedge clk); valid_in = 0; a = 16'sd77; b = 16'sd77;                 // not valid: must not accumulate
        repeat (6) @(negedge clk);
        if (acc !== 40'sd940000) begin $display("FAIL: acc=%0d expected 940000", acc); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
