// A UART front end for the accelerator: load a vector, stream weights, run a row, read the result.
//
// Every command is twelve bytes, 8N1, LSB first, default 115200 baud at 50 MHz:
//
//   byte 0      command
//   bytes 1..3  arguments a0, a1, a2
//   bytes 4..11 eight data bytes, LSB first
//
//   01  weight beat   a0 = flags (bit 0 = w_scale, bit 1 = w_last), data = eight int8 weights
//   02  activation    a0 = word 0..19, data = eight int8 values
//   03  act scale     a0 = block 0..4, data[0..1] = the fp16 scale
//   04  start         begin a row, a0 = the residual element to add
//   05  residual      a0 = word 0..31, data[0..3] = float32
//
// A result comes back as 'CC' followed by the float32, four bytes LSB first.
//
// Nothing is preloaded: a host that wants the ROM demo's single row sends 02 and 03 for the activation
// vector, 05 for a zeroed residual, 04 to start and then 01 five times per row.
module uart_top #(
    parameter integer CLKS_PER_BIT = 434
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        rxd,
    output wire        txd,
    output wire [31:0] y,                 // the last result, for LEDs
    output wire        done               // a result has arrived since the last start
);
    // ---------------------------------------------------------------- serial
    wire [7:0] rx_data;
    wire       rx_valid;
    reg        tx_send;
    reg  [7:0] tx_data;
    wire       tx_busy;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst(rst), .rxd(rxd), .data(rx_data), .valid(rx_valid));
    uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk(clk), .rst(rst), .data(tx_data), .send(tx_send), .txd(txd), .busy(tx_busy));

    // ---------------------------------------------------------------- accelerator
    reg         start, w_valid, w_scale, w_last;
    reg  [63:0] w_data;
    reg         a_we, s_we, r_we;
    reg  [4:0]  a_addr, r_addr;
    reg  [63:0] a_data;
    reg  [2:0]  s_addr;
    reg  [15:0] s_data;
    reg  [31:0] r_wdata;
    reg  [4:0]  r_sel;
    wire        w_ready, y_valid;
    wire [31:0] y_engine;

    llm_accel u_accel (
        .clk(clk), .rst(rst), .start(start),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
        .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
        .r_we(r_we), .r_addr(r_addr), .r_wdata(r_wdata), .r_sel(r_sel),
        .w_ready(w_ready), .y_valid(y_valid), .y(y_engine));

    // ---------------------------------------------------------------- command frame
    reg [7:0]  cmd;
    reg [23:0] args;                       // a0 in [7:0], a1 in [15:8], a2 in [23:16]
    reg [63:0] wsh;
    reg [3:0]  byteidx;                    // 0 = command, 1..3 = args, 4..11 = data
    reg        have_beat;
    reg  [63:0] beat_data;
    reg  [7:0]  beat_flags;
    reg         start_r;

    assign w_valid = have_beat & w_ready;
    assign start   = start_r;

    wire [63:0] frame_data = {rx_data, wsh[63:8]};

    always @(posedge clk) begin
        if (rst) begin
            cmd        <= 8'd0;
            args       <= 24'd0;
            wsh        <= 64'd0;
            byteidx    <= 4'd0;
            have_beat  <= 1'b0;
            beat_data  <= 64'd0;
            beat_flags <= 8'd0;
            start_r    <= 1'b0;
            w_scale    <= 1'b0;
            w_last     <= 1'b0;
            w_data     <= 64'd0;
            a_we       <= 1'b0;
            s_we       <= 1'b0;
            r_we       <= 1'b0;
            a_addr     <= 5'd0;
            s_addr     <= 3'd0;
            r_addr     <= 5'd0;
            a_data     <= 64'd0;
            s_data     <= 16'd0;
            r_wdata    <= 32'd0;
            r_sel      <= 5'd0;
        end else begin
            start_r <= 1'b0;
            a_we    <= 1'b0;
            s_we    <= 1'b0;
            r_we    <= 1'b0;
            if (have_beat && w_ready)
                have_beat <= 1'b0;

            if (rx_valid) begin
                case (byteidx)
                    4'd0: begin
                        cmd     <= rx_data;
                        byteidx <= 4'd1;
                    end
                    4'd1: begin
                        args[7:0] <= rx_data;
                        byteidx   <= 4'd2;
                    end
                    4'd2: begin
                        args[15:8] <= rx_data;
                        byteidx    <= 4'd3;
                    end
                    4'd3: begin
                        args[23:16] <= rx_data;
                        wsh         <= 64'd0;
                        byteidx     <= 4'd4;
                    end
                    4'd11: begin
                        byteidx <= 4'd0;
                        case (cmd)
                            8'h01: begin                       // weight beat
                                have_beat  <= 1'b1;
                                beat_data  <= frame_data;
                                beat_flags <= args[7:0];
                                w_data     <= frame_data;
                                w_scale    <= args[0];
                                w_last     <= args[1];
                            end
                            8'h02: begin                       // activation word
                                a_we   <= 1'b1;
                                a_addr <= args[4:0];
                                a_data <= frame_data;
                            end
                            8'h03: begin                       // activation scale
                                s_we   <= 1'b1;
                                s_addr <= args[2:0];
                                s_data <= frame_data[15:0];
                            end
                            8'h04: begin                       // start a row
                                start_r <= 1'b1;
                                r_sel   <= args[4:0];
                            end
                            8'h05: begin                       // residual word
                                r_we    <= 1'b1;
                                r_addr  <= args[4:0];
                                r_wdata <= frame_data[31:0];
                            end
                            default: ;
                        endcase
                    end
                    default: begin
                        wsh     <= frame_data;
                        byteidx <= byteidx + 4'd1;
                    end
                endcase
            end
        end
    end

    // ---------------------------------------------------------------- send the result back
    reg [2:0]  tx_left;
    reg [31:0] tx_val;
    reg [31:0] y_r;
    reg        done_r;
    reg        tx_gap;                     // one idle bit between bytes keeps a host's framing simple

    assign y    = y_r;
    assign done = done_r;

    always @(posedge clk) begin
        if (rst) begin
            tx_left <= 3'd0;
            tx_val  <= 32'd0;
            tx_send <= 1'b0;
            tx_data <= 8'd0;
            tx_gap  <= 1'b0;
            y_r     <= 32'd0;
            done_r  <= 1'b0;
        end else begin
            tx_send <= 1'b0;
            if (start_r) begin
                done_r <= 1'b0;
            end else if (y_valid) begin
                y_r     <= y_engine;
                tx_val  <= y_engine;
                tx_left <= 3'd5;
                done_r  <= 1'b1;
            end else if (tx_left != 3'd0 && !tx_busy && !tx_send) begin
                if (tx_gap) begin
                    tx_gap <= 1'b0;
                end else begin
                    tx_data <= (tx_left == 3'd5) ? 8'hCC : tx_val[7:0];
                    tx_send <= 1'b1;
                    if (tx_left != 3'd5)
                        tx_val <= {8'd0, tx_val[31:8]};
                    tx_left <= tx_left - 3'd1;
                    tx_gap  <= 1'b1;
                end
            end
        end
    end
endmodule
