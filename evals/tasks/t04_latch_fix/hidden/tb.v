`timescale 1ns/1ps
module tb;
    reg [3:0] code; wire [3:0] ctrl; integer errors = 0, i, k;
    reg [3:0] t [0:15];
    cmd_decode dut (.code(code), .ctrl(ctrl));
    initial begin
        t[0] = 4'b0001; t[1] = 4'b0010; t[2] = 4'b0100; t[3] = 4'b1000; t[4] = 4'b0011; t[5] = 4'b0110; t[6] = 4'b1100; t[7] = 4'b1001;
        for (i = 8; i < 16; i = i + 1) t[i] = 4'b0000;
        for (k = 0; k < 64; k = k + 1) begin          // walk the codes in a scrambled order so a held value would show
            code = (k * 5 + 3) % 16; #1;
            if (ctrl !== t[code]) begin $display("FAIL: code=%0d ctrl=%b expected %b", code, ctrl, t[code]); errors = errors + 1; end
            code = 4'd7; #1; code = 4'd12 + (k % 4); #1;
            if (ctrl !== 4'b0000) begin $display("FAIL: code=%0d ctrl=%b expected 0000", code, ctrl); errors = errors + 1; end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
