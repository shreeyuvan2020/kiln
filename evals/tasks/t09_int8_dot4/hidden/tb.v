`timescale 1ns/1ps
module tb;
    localparam N = 485;
    reg clk = 0, rst = 1, valid_in = 0; reg [31:0] a = 0, b = 0; wire valid_out; wire signed [17:0] sum;
    reg [31:0] va [0:N-1]; reg [31:0] vb [0:N-1]; reg [17:0] ve [0:N-1];
    reg ev [0:4095]; reg [17:0] ee [0:4095];
    integer errors = 0, cyc = 0, idx = 0, s1 = 3, s2 = 8, s3 = 21; reg take;
    int8_dot4 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .valid_out(valid_out), .sum(sum));
    always #5 clk = ~clk;
    initial begin
        $readmemh("a.hex", va); $readmemh("b.hex", vb); $readmemh("exp.hex", ve);
        repeat (3) @(negedge clk); rst = 0;
        while (idx < N || cyc < idx + 8 + 2 * N) begin
            // the outputs seen now belong to the inputs driven two cycles ago
            if (cyc >= 2) begin
                if (ev[cyc - 2]) begin
                    if (valid_out !== 1'b1 || sum !== ve_at(cyc - 2)) begin
                        errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d valid_out=%b sum=%0d expected %0d", cyc, valid_out, sum, $signed(ve_at(cyc - 2)));
                    end
                end else if (valid_out !== 1'b0) begin
                    errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d valid_out=%b with no valid input two cycles earlier", cyc, valid_out);
                end
            end
            take = (idx < N) && (cyc < 120 || ($urandom(s3) % 3 != 0));     // first 120 cycles back to back, then gaps
            if (take) begin a = va[idx]; b = vb[idx]; valid_in = 1; ev[cyc] = 1; ee[cyc] = ve[idx]; idx = idx + 1; end
            else begin a = $urandom(s1); b = $urandom(s2); valid_in = 0; ev[cyc] = 0; ee[cyc] = 0; end    // garbage when not valid
            cyc = cyc + 1;
            @(negedge clk);
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
    function [17:0] ve_at(input integer c); ve_at = ee[c]; endfunction
endmodule
