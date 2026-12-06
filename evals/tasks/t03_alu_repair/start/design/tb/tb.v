`timescale 1ns/1ps
module tb;
    reg  [15:0] a, b; reg [2:0] op; wire [15:0] y; wire zero; integer errors = 0;
    alu dut (.a(a), .b(b), .op(op), .y(y), .zero(zero));
    task check(input [15:0] ea);
        begin #1; if (y !== ea) begin $display("FAIL: op=%0d a=%h b=%h y=%h expected %h", op, a, b, y, ea); errors = errors + 1; end end
    endtask
    initial begin
        a = 16'd7;   b = 16'd5; op = 0; check(16'd12);
        op = 1; check(16'd2);
        op = 2; check(16'd5);
        op = 3; check(16'd7);
        op = 4; check(16'd2);
        op = 5; check(16'd224);
        op = 6; check(16'd0);
        a = 16'hFFFF; b = 16'd1; op = 7; check(16'd1);     // -1 < 1 (signed)
        a = 16'd1; b = 16'hFFFF; op = 7; check(16'd0);
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
