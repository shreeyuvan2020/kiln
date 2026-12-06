`timescale 1ns/1ps
module tb;
    reg [3:0] code; wire [3:0] ctrl; integer errors = 0, i;
    reg [3:0] expect_tab [0:7];
    cmd_decode dut (.code(code), .ctrl(ctrl));
    initial begin
        expect_tab[0] = 4'b0001; expect_tab[1] = 4'b0010; expect_tab[2] = 4'b0100; expect_tab[3] = 4'b1000;
        expect_tab[4] = 4'b0011; expect_tab[5] = 4'b0110; expect_tab[6] = 4'b1100; expect_tab[7] = 4'b1001;
        for (i = 0; i < 8; i = i + 1) begin
            code = i; #1;
            if (ctrl !== expect_tab[i]) begin $display("FAIL: code=%0d ctrl=%b", code, ctrl); errors = errors + 1; end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
