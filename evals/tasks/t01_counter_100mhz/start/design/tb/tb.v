`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, en = 0; wire [7:0] count; integer errors = 0;
    top dut (.clk(clk), .rst(rst), .en(en), .count(count));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(posedge clk); rst <= 0; en <= 1; repeat (10) @(posedge clk); @(negedge clk);
        if (count !== 8'd10) begin $display("FAIL: count=%0d, expected 10", count); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
