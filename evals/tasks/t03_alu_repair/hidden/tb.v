`timescale 1ns/1ps
module tb;
    reg  [15:0] a, b; reg [2:0] op; wire [15:0] y; wire zero; integer errors = 0, i, s1 = 17, s2 = 99; reg [15:0] e;
    alu dut (.a(a), .b(b), .op(op), .y(y), .zero(zero));
    function [15:0] model(input [15:0] x, input [15:0] z, input [2:0] o);
        case (o)
            0: model = x + z;  1: model = x - z;  2: model = x & z;  3: model = x | z;
            4: model = x ^ z;  5: model = x << z[3:0];  6: model = x >> z[3:0];
            default: model = ($signed(x) < $signed(z)) ? 16'd1 : 16'd0;
        endcase
    endfunction
    initial begin
        for (i = 0; i < 3000; i = i + 1) begin
            a = $urandom(s1); b = $urandom(s2); op = i % 8;
            if (i % 11 == 0) b = a; if (i % 17 == 0) a = 16'h8000;
            e = model(a, b, op); #1;
            if (y !== e || zero !== (e == 0)) begin
                errors = errors + 1; if (errors < 5) $display("FAIL: op=%0d a=%h b=%h y=%h zero=%b expected %h", op, a, b, y, zero, e);
            end
        end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
