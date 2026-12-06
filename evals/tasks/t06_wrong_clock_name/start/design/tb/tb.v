`timescale 1ns/1ps
module tb;
    reg sysclk = 0, rst = 1; reg [7:0] din = 8'd3; wire [15:0] total; integer errors = 0;
    accum8 dut (.sysclk(sysclk), .rst(rst), .din(din), .total(total));
    always #5 sysclk = ~sysclk;
    initial begin
        repeat (2) @(posedge sysclk); rst <= 0; repeat (5) @(posedge sysclk); @(negedge sysclk);
        if (total !== 16'd15) begin $display("FAIL: total=%0d expected 15", total); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
