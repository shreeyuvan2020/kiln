`timescale 1ns/1ps
module tb;
    localparam N = 522;
    reg clk = 0; reg signed [31:0] acc = 0; reg [15:0] mult = 1; reg [4:0] shift = 1; wire signed [7:0] q;
    reg [31:0] va [0:N-1]; reg [15:0] vm [0:N-1]; reg [4:0] vs [0:N-1]; reg [7:0] ve [0:N-1];
    integer errors = 0, i;
    requant dut (.clk(clk), .acc(acc), .mult(mult), .shift(shift), .q(q));
    always #5 clk = ~clk;
    initial begin
        $readmemh("acc.hex", va); $readmemh("mult.hex", vm); $readmemh("shift.hex", vs); $readmemh("exp.hex", ve);
        // one new input every clock cycle; the output three cycles after an input belongs to it
        for (i = 0; i < N + 3; i = i + 1) begin
            @(negedge clk);
            if (i >= 3 && q !== ve[i - 3]) begin errors = errors + 1; if (errors < 6) $display("FAIL: vector %0d acc=%0d mult=%0d shift=%0d q=%0d expected %0d", i - 3, $signed(va[i-3]), vm[i-3], vs[i-3], q, $signed(ve[i-3])); end
            if (i < N) begin acc = va[i]; mult = vm[i]; shift = vs[i]; end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
