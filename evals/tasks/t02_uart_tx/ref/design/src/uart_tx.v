module uart_tx #(parameter CLKS_PER_BIT = 16) (
    input        clk,
    input        rst,
    input  [7:0] data,
    input        start,
    output reg   tx,
    output       busy
);
    reg        active;
    reg [3:0]  bit_i;
    reg [15:0] cnt;
    reg [7:0]  sh;
    assign busy = active;
    always @(posedge clk) begin
        if (rst) begin
            tx <= 1'b1; active <= 1'b0; bit_i <= 4'd0; cnt <= 16'd0; sh <= 8'd0;
        end else if (!active) begin
            if (start) begin
                active <= 1'b1; sh <= data; bit_i <= 4'd0; cnt <= 16'd0; tx <= 1'b0;
            end
        end else if (cnt == CLKS_PER_BIT - 1) begin
            cnt <= 16'd0;
            if (bit_i == 4'd9) begin
                active <= 1'b0; tx <= 1'b1;
            end else begin
                bit_i <= bit_i + 4'd1;
                tx <= (bit_i == 4'd8) ? 1'b1 : sh[bit_i[2:0]];
            end
        end else begin
            cnt <= cnt + 16'd1;
        end
    end
endmodule
