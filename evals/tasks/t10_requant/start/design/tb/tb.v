`timescale 1ns/1ps
module tb;
    reg clk = 0; reg signed [31:0] acc = 0; reg [15:0] mult = 1; reg [4:0] shift = 1; wire signed [7:0] q; integer errors = 0;
    requant dut (.clk(clk), .acc(acc), .mult(mult), .shift(shift), .q(q));
    always #5 clk = ~clk;
    task check(input signed [31:0] a, input [15:0] m, input [4:0] s, input signed [7:0] e);
        begin
            @(negedge clk); acc = a; mult = m; shift = s;
            repeat (3) @(negedge clk);                      // latency 3
            if (q !== e) begin $display("FAIL: acc=%0d mult=%0d shift=%0d q=%0d expected %0d", a, m, s, q, e); errors = errors + 1; end
        end
    endtask
    initial begin
        check(32'sd3, 16'd1, 5'd1, 8'sd2);          // 3/2 = 1.5 -> 2 (half away from zero)
        check(-32'sd3, 16'd1, 5'd1, -8'sd2);
        check(32'sd1000, 16'd1, 5'd1, 8'sd127);     // saturates
        check(-32'sd1000, 16'd1, 5'd1, -8'sd128);
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
