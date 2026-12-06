`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, valid_in = 0; reg [31:0] a = 0, b = 0; wire valid_out; wire signed [17:0] sum; integer errors = 0;
    int8_dot4 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .valid_out(valid_out), .sum(sum));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk); rst = 0;
        // cycle n: apply {1,2,3,4} . {5,6,7,8} = 5+12+21+32 = 70   (element 0 is the low byte)
        @(negedge clk); a = 32'h04030201; b = 32'h08070605; valid_in = 1;
        @(negedge clk); valid_in = 0;
        @(negedge clk);                                              // cycle n+2: the result
        if (valid_out !== 1'b1 || sum !== 18'sd70) begin $display("FAIL: valid_out=%b sum=%0d", valid_out, sum); errors = errors + 1; end
        // -128 * -128 four times = 65536 needs all 18 bits
        valid_in = 1; a = 32'h80808080; b = 32'h80808080;
        @(negedge clk); valid_in = 0;
        @(negedge clk);                                              // two cycles after the operands: the result
        if (valid_out !== 1'b1 || sum !== 18'sd65536) begin $display("FAIL: valid_out=%b sum=%0d", valid_out, sum); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
