`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, valid_in = 0; reg [63:0] a = 0, b = 0; wire valid_out; wire signed [18:0] sum; integer errors = 0, i;
    int8_dot8 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .valid_out(valid_out), .sum(sum));
    always #6.25 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk); rst = 0;
        // cycle n: {1..8} . {1..8} = 204
        @(negedge clk); a = 64'h0807060504030201; b = 64'h0807060504030201; valid_in = 1;
        @(negedge clk); valid_in = 0;
        repeat (4) @(negedge clk);                                   // cycle n+5: the result
        if (valid_out !== 1'b1 || sum !== 19'sd204) begin $display("FAIL: valid_out=%b sum=%0d expected 204", valid_out, sum); errors = errors + 1; end
        // eight times -128 * -128 = 131072 needs all 19 bits
        valid_in = 1; a = {8{8'h80}}; b = {8{8'h80}};
        @(negedge clk); valid_in = 0;
        repeat (4) @(negedge clk);
        if (valid_out !== 1'b1 || sum !== 19'sd131072) begin $display("FAIL: valid_out=%b sum=%0d expected 131072", valid_out, sum); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
