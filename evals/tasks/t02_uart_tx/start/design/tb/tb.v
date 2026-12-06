`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, start = 0; reg [7:0] data = 0; wire tx, busy; integer t, errors = 0;
    uart_tx #(.CLKS_PER_BIT(4)) dut (.clk(clk), .rst(rst), .data(data), .start(start), .tx(tx), .busy(busy));
    always #5 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk); rst = 0;
        @(negedge clk); data = 8'h55; start = 1;
        @(negedge clk); start = 0;                       // the clock edge in between accepted the byte; tx is now the start bit
        if (tx !== 1'b0 || busy !== 1'b1) begin $display("FAIL: no start bit"); errors = errors + 1; end
        for (t = 1; t < 41; t = t + 1) @(negedge clk);      // 4 clocks per bit, 10 bits: busy through cycle 39, idle from cycle 40
        if (tx !== 1'b1 || busy !== 1'b0) begin $display("FAIL: not idle after the frame"); errors = errors + 1; end
        if (errors == 0) $display("PASS: basic frame seen");
        $finish;
    end
endmodule
