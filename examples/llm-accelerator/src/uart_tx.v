// 8N1 UART transmitter: one start bit, eight data bits (LSB first), one stop bit, no parity.
// CLKS_PER_BIT is the clock rate divided by the baud rate; the default is 115200 baud at 50 MHz.
module uart_tx #(
    parameter integer CLKS_PER_BIT = 434
) (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] data,
    input  wire       send,
    output reg        txd,
    output reg        busy
);
    localparam [1:0] IDLE = 2'd0, DATA = 2'd1, STOP = 2'd2;

    reg [1:0]  state;
    reg [15:0] cnt;
    reg [3:0]  bitn;                   // 0..7 are the data bits, 8 starts the stop bit
    reg [7:0]  sh;

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            txd   <= 1'b1;
            busy  <= 1'b0;
            cnt   <= 16'd0;
            bitn  <= 4'd0;
            sh    <= 8'd0;
        end else begin
            case (state)
                IDLE: begin
                    txd <= 1'b1;
                    if (send) begin
                        sh    <= data;
                        txd   <= 1'b0;                    // start bit
                        busy  <= 1'b1;
                        cnt   <= CLKS_PER_BIT - 1;
                        bitn  <= 4'd0;
                        state <= DATA;
                    end
                end
                DATA: begin
                    if (cnt == 16'd0) begin
                        cnt <= CLKS_PER_BIT - 1;
                        // the bit is driven at the start of its own period, so bit 7 needs one more
                        // transition than there are bits: at bitn 8 the stop bit begins
                        if (bitn == 4'd8) begin
                            txd   <= 1'b1;
                            state <= STOP;
                        end else begin
                            txd  <= sh[0];
                            sh   <= {1'b0, sh[7:1]};
                            bitn <= bitn + 4'd1;
                        end
                    end else begin
                        cnt <= cnt - 16'd1;
                    end
                end
                STOP: begin
                    txd <= 1'b1;
                    if (cnt == 16'd0) begin
                        busy  <= 1'b0;
                        state <= IDLE;
                    end else begin
                        cnt <= cnt - 16'd1;
                    end
                end
            endcase
        end
    end
endmodule
