`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, start = 0; reg [7:0] data = 0;
    wire tx16, busy16, tx3, busy3; integer errors = 0, n;
    uart_tx #(.CLKS_PER_BIT(16)) d16 (.clk(clk), .rst(rst), .data(data), .start(start), .tx(tx16), .busy(busy16));
    uart_tx #(.CLKS_PER_BIT(3))  d3  (.clk(clk), .rst(rst), .data(data), .start(start), .tx(tx3),  .busy(busy3));
    always #5 clk = ~clk;
    reg [7:0] bytes [0:7];
    // Drives both DUTs with the same start pulse; checks each one's pin cycle by cycle. A start pulse in the middle of a frame
    // must be ignored. t = 0 is the cycle after the edge that accepted `start`.
    task send(input [7:0] b);
        integer t, bn, cpb_max; reg e16, e3;
        begin
            @(negedge clk); data = b; start = 1;
            @(negedge clk); start = 0;
            cpb_max = 160;
            for (t = 0; t < cpb_max; t = t + 1) begin
                bn = t / 16; e16 = (bn == 0) ? 1'b0 : (bn == 9) ? 1'b1 : b[bn - 1];
                if (t < 160) begin
                    if (tx16 !== e16 || busy16 !== 1'b1) begin errors = errors + 1; if (errors < 6) $display("FAIL: cpb16 byte=%h t=%0d tx=%b busy=%b expected tx=%b", b, t, tx16, busy16, e16); end
                end
                if (t < 30) begin
                    bn = t / 3; e3 = (bn == 0) ? 1'b0 : (bn == 9) ? 1'b1 : b[bn - 1];
                    if (tx3 !== e3 || busy3 !== 1'b1) begin errors = errors + 1; if (errors < 6) $display("FAIL: cpb3 byte=%h t=%0d tx=%b busy=%b expected tx=%b", b, t, tx3, busy3, e3); end
                end else if (t == 30) begin
                    if (tx3 !== 1'b1 || busy3 !== 1'b0) begin errors = errors + 1; if (errors < 6) $display("FAIL: cpb3 not idle at t=30"); end
                end
                if (t == 20 || t == 50) begin data = ~b; start = 1; end      // spurious start while busy
                @(negedge clk); start = 0;
            end
            if (tx16 !== 1'b1 || busy16 !== 1'b0) begin errors = errors + 1; if (errors < 6) $display("FAIL: cpb16 not idle after frame"); end
        end
    endtask
    initial begin
        bytes[0] = 8'h55; bytes[1] = 8'h00; bytes[2] = 8'hFF; bytes[3] = 8'hA3; bytes[4] = 8'h01; bytes[5] = 8'h80; bytes[6] = 8'h7E; bytes[7] = 8'hC9;
        repeat (3) @(negedge clk); rst = 0;
        if (tx16 !== 1'b1 || busy16 !== 1'b0) begin errors = errors + 1; $display("FAIL: not idle after reset"); end
        for (n = 0; n < 8; n = n + 1) begin send(bytes[n]); repeat (n % 3) @(negedge clk); end
        // synchronous reset in the middle of a frame returns to idle
        @(negedge clk); data = 8'h3C; start = 1; @(negedge clk); start = 0; repeat (20) @(negedge clk);
        rst = 1; @(negedge clk); rst = 0;
        if (tx16 !== 1'b1 || busy16 !== 1'b0 || busy3 !== 1'b0) begin errors = errors + 1; $display("FAIL: reset did not return to idle"); end
        send(8'h96);
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
