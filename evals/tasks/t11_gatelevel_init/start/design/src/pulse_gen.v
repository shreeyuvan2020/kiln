// Divide-by-10 pulse generator: while `en` is high, `phase` counts 0..9 and `pulse` is high for one cycle each time phase wraps.
// `rst` (synchronous, active high) sets phase to 9 (so the first pulse comes one enabled cycle later) and clears pulse.
module pulse_gen (
    input  wire       clk,
    input  wire       rst,
    input  wire       en,
    output reg        pulse,
    output reg  [3:0] phase
);
    initial phase = 4'd9;
    always @(posedge clk) begin
        if (rst) pulse <= 1'b0;
        else if (en) begin
            if (phase == 4'd9) begin phase <= 4'd0; pulse <= 1'b1; end
            else begin phase <= phase + 4'd1; pulse <= 1'b0; end
        end else pulse <= 1'b0;
    end
endmodule
