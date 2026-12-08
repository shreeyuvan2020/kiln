`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, en = 0; wire pulse; wire [3:0] phase; integer errors = 0, n = 0, i;
    pulse_gen dut (.clk(clk), .rst(rst), .en(en), .pulse(pulse), .phase(phase));
    always #5 clk = ~clk;
    initial begin
        repeat (2) @(negedge clk); rst = 0;
        @(negedge clk); en = 1;
        for (i = 0; i < 30; i = i + 1) begin @(negedge clk); if (pulse) n = n + 1; end
        if (n !== 3) begin $display("FAIL: %0d pulses in 30 enabled cycles, expected 3", n); errors = errors + 1; end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
