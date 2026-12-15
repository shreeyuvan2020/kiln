// A UART front end for the accelerator: stream a row's weights over serial and read its result back.
//
// The activation vector is fixed (the same one the ROM wrapper uses, one position of mini32's layer 0),
// so the host only has to send weights. After reset the wrapper writes that vector, its scales and a
// zeroed residual buffer into the accelerator, then listens.
//
// Protocol, 8N1, LSB first, default 115200 baud at 50 MHz:
//   'AA'            pulse start: begin a row
//   <flags><8 data> one weight beat; bit 0 of flags = w_scale, bit 1 = w_last, data LSB first
//
// The result comes out on y/done (LEDs on a board) rather than back over the wire: a transmitter would
// need the host's baud rate and a framing convention, and the receive path is what makes the board
// useful. Sending results back is the next step.
module uart_top #(
    parameter integer CLKS_PER_BIT = 434
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        rxd,
    output wire [31:0] y,                 // the last result, for LEDs
    output wire        done               // a result has arrived since the last start
);
    // ---------------------------------------------------------------- the fixed activation vector
    // block 0 of L0.attn_norm.q8, the same bytes fpga_top's ROM holds
    function [63:0] a_rom(input [1:0] word);
        case (word)
            2'd0: a_rom = 64'hcb7fcb2317fc08f8;
            2'd1: a_rom = 64'h1845f61ef1004325;
            2'd2: a_rom = 64'hbcb6f131bb41ecb9;
            2'd3: a_rom = 64'he8a6d9ebc8c520f3;
        endcase
    endfunction

    // ---------------------------------------------------------------- serial
    wire [7:0] rx_data;
    wire       rx_valid;

    uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst(rst), .rxd(rxd), .data(rx_data), .valid(rx_valid));

    // ---------------------------------------------------------------- accelerator
    reg         start, w_valid, w_scale, w_last;
    reg  [63:0] w_data;
    reg         a_we, s_we, r_we;
    reg  [4:0]  a_addr, r_addr;
    reg  [63:0] a_data;
    reg  [2:0]  s_addr;
    reg  [15:0] s_data;
    reg  [31:0] r_wdata;
    wire        w_ready, y_valid;
    wire [31:0] y_engine;

    llm_accel u_accel (
        .clk(clk), .rst(rst), .start(start),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
        .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
        .r_we(r_we), .r_addr(r_addr), .r_wdata(r_wdata), .r_sel(5'd0),
        .w_ready(w_ready), .y_valid(y_valid), .y(y_engine));

    // ---------------------------------------------------------------- bring-up: load the vector
    // 20 activation words, 5 scales, 32 residual zeros, then ready
    reg [5:0] init;
    wire      ready = (init == 6'd57);

    always @(posedge clk) begin
        if (rst) begin
            init <= 6'd0;
            a_we <= 1'b0; a_addr <= 5'd0; a_data <= 64'd0;
            s_we <= 1'b0; s_addr <= 3'd0; s_data <= 16'd0;
            r_we <= 1'b0; r_addr <= 5'd0; r_wdata <= 32'd0;
        end else if (!ready) begin
            init <= init + 6'd1;
            if (init < 6'd20) begin
                a_we   <= 1'b1;
                a_addr <= init[4:0];
                a_data <= (init < 6'd4) ? a_rom(init[1:0]) : 64'd0;
            end else if (init < 6'd25) begin
                a_we   <= 1'b0;
                s_we   <= 1'b1;
                s_addr <= init[2:0] - 3'd4;             // 20 -> 0, ..., 24 -> 4
                s_data <= (init == 6'd20) ? 16'h24fb : 16'd0;
            end else begin
                s_we    <= 1'b0;
                r_we    <= 1'b1;
                r_addr  <= init[4:0] - 5'd25;
                r_wdata <= 32'd0;
            end
        end else begin
            a_we <= 1'b0;
            s_we <= 1'b0;
            r_we <= 1'b0;
        end
    end

    // ---------------------------------------------------------------- commands and weight frames
    // 'AA' starts a row; otherwise the first byte of a frame is flags, then eight data bytes.
    reg [7:0]  flags;
    reg [63:0] wsh;
    reg [3:0]  byteidx;                // 0 = flags, 1..8 = data, 8 completes the frame
    reg        have_beat;
    reg  [63:0] beat_data;
    reg  [7:0]  beat_flags;
    reg         start_r;

    assign w_valid = have_beat & w_ready;
    assign start   = start_r;

    always @(posedge clk) begin
        if (rst) begin
            flags      <= 8'd0;
            wsh        <= 64'd0;
            byteidx    <= 4'd0;
            have_beat  <= 1'b0;
            beat_data  <= 64'd0;
            beat_flags <= 8'd0;
            start_r    <= 1'b0;
            w_scale    <= 1'b0;
            w_last     <= 1'b0;
            w_data     <= 64'd0;
        end else begin
            start_r <= 1'b0;
            if (have_beat && w_ready)
                have_beat <= 1'b0;
            if (rx_valid) begin
                if (rx_data == 8'hAA) begin
                    start_r <= 1'b1;
                    byteidx <= 4'd0;
                end else if (byteidx == 4'd0) begin
                    flags   <= rx_data;
                    byteidx <= 4'd1;
                end else if (byteidx == 4'd8) begin
                    byteidx    <= 4'd0;
                    have_beat  <= 1'b1;
                    beat_data  <= {rx_data, wsh[63:8]};
                    beat_flags <= flags;
                    w_data     <= {rx_data, wsh[63:8]};
                    w_scale    <= flags[0];
                    w_last     <= flags[1];
                end else begin
                    wsh     <= {rx_data, wsh[63:8]};
                    byteidx <= byteidx + 4'd1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- result
    reg [31:0] y_r;
    reg        done_r;

    assign y    = y_r;
    assign done = done_r;

    always @(posedge clk) begin
        if (rst) begin
            y_r    <= 32'd0;
            done_r <= 1'b0;
        end else if (start_r) begin
            done_r <= 1'b0;
        end else if (y_valid) begin
            y_r    <= y_engine;
            done_r <= 1'b1;
        end
    end
endmodule
