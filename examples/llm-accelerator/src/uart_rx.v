// 8N1 UART receiver: one start bit, eight data bits (LSB first), one stop bit, no parity.
// CLKS_PER_BIT is the clock rate divided by the baud rate; the default is 115200 baud at 50 MHz.
module uart_rx #(
    parameter integer CLKS_PER_BIT = 434
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rxd,
    output reg  [7:0] data,
    output reg        valid
);
    localparam [1:0] IDLE = 2'd0, START = 2'd1, DATA = 2'd2, STOP = 2'd3;

    reg [1:0]  state;
    reg [15:0] cnt;
    reg [2:0]  bitn;
    reg [7:0]  sh;
    reg        rx1, rx2;                  // two flops so a metastable rxd cannot reach the state machine

    always @(posedge clk) begin
        rx1 <= rxd;
        rx2 <= rx1;
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            valid <= 1'b0;
            cnt   <= 16'd0;
            bitn  <= 3'd0;
            sh    <= 8'd0;
            data  <= 8'd0;
        end else begin
            valid <= 1'b0;
            case (state)
                IDLE: begin
                    if (!rx2) begin
                        cnt   <= CLKS_PER_BIT / 2;      // sample the middle of the start bit
                        state <= START;
                    end
                end
                START: begin
                    if (cnt == 16'd0) begin
                        if (!rx2) begin                   // still low: a real start bit
                            cnt   <= CLKS_PER_BIT - 1;
                            bitn  <= 3'd0;
                            state <= DATA;
                        end else begin
                            state <= IDLE;                // a glitch
                        end
                    end else begin
                        cnt <= cnt - 16'd1;
                    end
                end
                DATA: begin
                    if (cnt == 16'd0) begin
                        sh <= {rx2, sh[7:1]};             // LSB first
                        if (bitn == 3'd7) begin
                            cnt   <= CLKS_PER_BIT - 1;
                            state <= STOP;
                        end else begin
                            bitn  <= bitn + 3'd1;
                            cnt   <= CLKS_PER_BIT - 1;
                        end
                    end else begin
                        cnt <= cnt - 16'd1;
                    end
                end
                STOP: begin
                    if (cnt == 16'd0) begin
                        data  <= sh;
                        valid <= 1'b1;
                        state <= IDLE;
                    end else begin
                        cnt <= cnt - 16'd1;
                    end
                end
            endcase
        end
    end
endmodule
