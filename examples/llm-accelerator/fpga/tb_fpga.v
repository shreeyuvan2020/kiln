// Self-checking testbench for fpga_top: pulse go, wait for done with a cycle cap, compare y with row 0
// of layer 0's q_proj (work/llm-accel/vectors/L0.q_proj.hex line 1) and print PASS or FAIL.
`timescale 1ns/1ps
module tb_fpga;
    localparam [31:0] WANT     = 32'hbf6766e2;
    localparam integer MAX_CYC = 200;

    reg         clk = 0, rst = 1, go = 0;
    wire [31:0] y;
    wire        done, busy;

    integer cycles;

    fpga_top dut (.clk(clk), .rst(rst), .go(go), .y(y), .done(done), .busy(busy));

    always #5 clk = ~clk;

    initial begin
        // reset for a couple of clocks, then release on a falling edge
        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        go = 1;
        @(negedge clk);
        go = 0;

        cycles = 0;
        while (!done && cycles < MAX_CYC) begin
            @(negedge clk);
            cycles = cycles + 1;
        end

        if (!done) begin
            $display("FAIL timeout: done not raised within %0d cycles (busy=%b)", MAX_CYC, busy);
        end else if (y !== WANT) begin
            $display("FAIL got %08x want %08x (after %0d cycles)", y, WANT, cycles);
        end else begin
            $display("PASS y = %08x == %08x after %0d cycles", y, WANT, cycles);
        end
        $finish;
    end
endmodule
