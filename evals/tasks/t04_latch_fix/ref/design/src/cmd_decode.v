module cmd_decode (
    input  [3:0] code,
    output reg [3:0] ctrl
);
    always @* begin
        case (code)
            4'd0: ctrl = 4'b0001;
            4'd1: ctrl = 4'b0010;
            4'd2: ctrl = 4'b0100;
            4'd3: ctrl = 4'b1000;
            4'd4: ctrl = 4'b0011;
            4'd5: ctrl = 4'b0110;
            4'd6: ctrl = 4'b1100;
            4'd7: ctrl = 4'b1001;
            default: ctrl = 4'b0000;
        endcase
    end
endmodule
