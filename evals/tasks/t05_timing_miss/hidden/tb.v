`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, valid_in = 0; reg signed [15:0] a = 0, b = 0; wire signed [39:0] acc;
    integer errors = 0, n, round, s1 = 5, s2 = 11, s3 = 23; reg signed [39:0] expected;
    mac16 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .acc(acc));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk); rst = 0;
        for (round = 0; round < 4; round = round + 1) begin
            expected = 0;
            for (n = 0; n < 150; n = n + 1) begin
                @(negedge clk);
                a = $urandom(s1); b = $urandom(s2);
                if (round == 1 && n < 20) begin a = -16'sd32768; b = -16'sd32768; end        // largest products
                valid_in = (round == 0) ? 1'b1 : ($urandom(s3) % 4 != 0);
                if (valid_in) expected = expected + a * b;
            end
            @(negedge clk); valid_in = 0; a = $urandom(s1); b = $urandom(s2);                // garbage while not valid
            repeat (6) @(negedge clk);                                                       // up to 5 cycles of latency allowed
            if (acc !== expected) begin errors = errors + 1; $display("FAIL: round %0d acc=%0d expected %0d", round, acc, expected); end
            rst = 1; @(negedge clk); rst = 0; @(negedge clk);
            if (acc !== 0) begin errors = errors + 1; $display("FAIL: round %0d acc not cleared by reset: %0d", round, acc); end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
