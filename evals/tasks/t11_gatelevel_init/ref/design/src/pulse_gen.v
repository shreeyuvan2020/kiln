module pulse_gen (
    input  wire       clk,
    input  wire       rst,
    input  wire       en,
    output reg        pulse,
    output reg  [3:0] phase
);
    always @(posedge clk) begin
        if (rst) begin phase <= 4'd9; pulse <= 1'b0; end
        else if (en) begin
            if (phase == 4'd9) begin phase <= 4'd0; pulse <= 1'b1; end
            else begin phase <= phase + 4'd1; pulse <= 1'b0; end
        end else pulse <= 1'b0;
    end
endmodule
