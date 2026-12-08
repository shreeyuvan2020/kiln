`timescale 1ns/1ps
module tb;
    localparam N = 485, L = 5, R = 200;
    reg clk = 0, rst = 1, valid_in = 0; reg [63:0] a = 0, b = 0; wire valid_out; wire signed [18:0] sum;
    reg [63:0] va [0:N-1]; reg [63:0] vb [0:N-1]; reg [18:0] ve [0:N-1];
    reg ev [0:4095]; reg [18:0] ee [0:4095];
    integer errors = 0, cyc = 0, idx = 0, s1 = 3, s2 = 8, s3 = 21, k; reg take;
    int8_dot8 dut (.clk(clk), .rst(rst), .valid_in(valid_in), .a(a), .b(b), .valid_out(valid_out), .sum(sum));
    always #6.25 clk = ~clk;
    initial begin
        $readmemh("a.hex", va); $readmemh("b.hex", vb); $readmemh("exp.hex", ve);
        for (k = 0; k < 4096; k = k + 1) ev[k] = 0;
        repeat (3) @(negedge clk);
        while (idx < N || cyc < idx + 8 + 2 * N) begin
            // the outputs seen now belong to the inputs driven L cycles ago
            if (cyc >= L) begin
                if (ev[cyc - L]) begin
                    if (valid_out !== 1'b1 || sum !== ee[cyc - L]) begin
                        errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d valid_out=%b sum=%0d expected %0d", cyc, valid_out, sum, $signed(ee[cyc - L]));
                    end
                end else if (valid_out !== 1'b0) begin
                    errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d valid_out=%b but no valid operands were applied %0d cycles earlier", cyc, valid_out, L);
                end
            end
            rst = (cyc == R);                                            // one reset pulse in the middle of the stream
            take = (idx < N) && (cyc < 120 || ($urandom(s3) % 3 != 0));
            if (take) begin a = va[idx]; b = vb[idx]; valid_in = 1; ev[cyc] = 1; ee[cyc] = ve[idx]; idx = idx + 1; end
            else begin a = {$urandom(s1), $urandom(s1)}; b = {$urandom(s2), $urandom(s2)}; valid_in = 0; ev[cyc] = 0; end
            if (cyc == R) for (k = cyc - L + 1; k <= cyc; k = k + 1) ev[k] = 0;   // operands still in the pipeline (or sampled with rst) are dropped
            cyc = cyc + 1;
            @(negedge clk);
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
