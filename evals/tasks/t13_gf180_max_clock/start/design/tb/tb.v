`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1; reg signed [7:0] a = -3, b = 7; wire signed [23:0] acc; integer errors = 0;
    mac8 dut (.clk(clk), .rst(rst), .a(a), .b(b), .acc(acc));
    always #5 clk = ~clk;
    initial begin
        repeat (2) @(posedge clk); rst <= 0; repeat (4) @(posedge clk); @(negedge clk);
        if (acc !== -24'sd84) begin $display("FAIL: acc=%0d expected -84", acc); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
