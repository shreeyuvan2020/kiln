`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, en = 0; wire pulse; wire [3:0] phase; integer errors = 0, i, k, n, first;
    pulse_gen dut (.clk(clk), .rst(rst), .en(en), .pulse(pulse), .phase(phase));
    always #5 clk = ~clk;
    initial begin
        repeat (2) @(negedge clk); rst = 0;
        for (k = 0; k < 3; k = k + 1) begin
            // after every reset the first pulse comes on the first enabled cycle, then every 10th
            @(negedge clk); en = 1; n = 0; first = -1;
            for (i = 0; i < 35; i = i + 1) begin
                @(negedge clk);
                if (pulse === 1'b1) begin n = n + 1; if (first < 0) first = i; end
                else if (pulse !== 1'b0) begin errors = errors + 1; if (errors < 4) $display("FAIL: pulse=%b in round %0d cycle %0d", pulse, k, i); end
            end
            if (n !== 4 || first !== 0) begin errors = errors + 1; $display("FAIL: round %0d: %0d pulses, first at %0d (expected 4, 0)", k, n, first); end
            en = 0; repeat (3) @(negedge clk);                       // a pause: phase must hold
            en = 1; repeat (3) @(negedge clk);
            rst = 1; @(negedge clk); rst = 0; en = 0;                // reset in the middle of a count
            @(negedge clk);
            if (pulse !== 1'b0 || phase !== 4'd9) begin errors = errors + 1; $display("FAIL: after rst pulse=%b phase=%0d", pulse, phase); end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
