// Wishbone slave for the Caravel management SoC: writes the layer's input buffers, streams one Q8_0
// weight beat at a time (stalling the wishbone write until the engine's w_ready), starts the layer,
// and latches the 32 result words. 32-bit word accesses; wbs_sel_i is ignored.
//
// Word index is wbs_adr_i[9:2] (the management SoC addresses the user area at 0x3000_0000; the upper
// address bits are ignored):
//
//   0x00-0x1F  x[0..31]               write
//   0x20-0x3F  position 0's k[0..31]  write
//   0x40-0x5F  position 0's v[0..31]  write
//   0x60-0x7F  attention norm w[0..31] write
//   0x80-0x9F  ffn norm w[0..31]      write
//   0xA0-0xBF  RoPE table[0..31]      write
//   0xC0       attention scale        write
//   0xC1       control                write bit 0 = start (clears done)
//   0xC2       weight data low 32     write
//   0xC3       weight data high 32    write
//   0xC4       weight send            write bit 0 = w_scale, bit 1 = w_last; ack waits for w_ready
//   0xC5       status                 read  bit 0 done, 1 row_req, 2 w_ready, 3 w_pending, 4 y_valid,
//                                             bits 12:9 phase, 17:13 row_idx, 22:18 y_addr
//   0xC6       y_data (last emitted)  read
//   0xE0-0xFF  result[0..31]          read
module wishbone_bridge (
    input  wire        wb_clk_i,
    input  wire        wb_rst_i,
    input  wire        wbs_stb_i,
    input  wire        wbs_cyc_i,
    input  wire        wbs_we_i,
    input  wire [3:0]  wbs_sel_i,
    input  wire [31:0] wbs_dat_i,
    input  wire [31:0] wbs_adr_i,
    output reg         wbs_ack_o,
    output reg  [31:0] wbs_dat_o,

    output reg         start,
    output reg         x_we,
    output reg  [4:0]  x_addr,
    output reg  [31:0] x_data,
    output reg         kv_we,
    output reg         kv_sel,
    output reg  [4:0]  kv_addr,
    output reg  [31:0] kv_data,
    output reg         nw_we,
    output reg         nw_sel,
    output reg  [4:0]  nw_addr,
    output reg  [31:0] nw_data,
    output reg         rp_we,
    output reg  [4:0]  rp_addr,
    output reg  [31:0] rp_data,
    output reg         sc_we,
    output reg  [31:0] sc_data,

    input  wire [3:0]  phase,
    input  wire        row_req,
    input  wire [4:0]  row_idx,
    output wire        w_valid,
    output reg         w_scale,
    output reg         w_last,
    output reg  [63:0] w_data,
    input  wire        w_ready,
    input  wire        y_valid,
    input  wire [4:0]  y_addr,
    input  wire [31:0] y_data,
    input  wire        done,
    output wire        irq
);
    localparam [1:0] S_IDLE = 2'd0, S_ACK = 2'd1, S_WWAIT = 2'd2;

    reg [1:0]  st;
    reg        w_pending;
    reg [31:0] w_lo, w_hi;
    reg        done_sticky;
    reg [31:0] ybuf [0:31];

    wire       acc = wbs_cyc_i && wbs_stb_i;
    wire [7:0] widx = wbs_adr_i[9:2];
    wire [31:0] status = {9'd0, y_addr, row_idx, phase, 4'd0, y_valid, w_pending, w_ready, row_req, done_sticky};

    // w_valid is only asserted while the engine is ready; w_data and the flags stay registered until
    // the beat is taken, so the wishbone write that triggers it can stall in S_WWAIT safely.
    assign w_valid = w_pending && w_ready;
    assign irq = done_sticky;

    reg [31:0] rdata;
    always @(*) begin
        if (widx >= 8'hE0)
            rdata = ybuf[widx[4:0]];
        else begin
            case (widx)
                8'hC5:   rdata = status;
                8'hC6:   rdata = y_data;
                8'hC8:   rdata = w_lo;
                8'hC9:   rdata = w_hi;
                default: rdata = 32'd0;
            endcase
        end
    end

    always @(posedge wb_clk_i) begin
        if (wb_rst_i) begin
            st          <= S_IDLE;
            wbs_ack_o   <= 1'b0;
            wbs_dat_o   <= 32'd0;
            start       <= 1'b0;
            x_we        <= 1'b0;
            kv_we       <= 1'b0;
            nw_we       <= 1'b0;
            rp_we       <= 1'b0;
            sc_we       <= 1'b0;
            w_scale     <= 1'b0;
            w_last      <= 1'b0;
            w_data      <= 64'd0;
            w_pending   <= 1'b0;
            w_lo        <= 32'd0;
            w_hi        <= 32'd0;
            done_sticky <= 1'b0;
        end else begin
            // one-cycle pulses unless a transfer sets them again
            start <= 1'b0;
            x_we  <= 1'b0;
            kv_we <= 1'b0;
            nw_we <= 1'b0;
            rp_we <= 1'b0;
            sc_we <= 1'b0;

            if (y_valid)
                ybuf[y_addr] <= y_data;
            if (done)
                done_sticky <= 1'b1;

            case (st)
                S_IDLE: begin
                    wbs_ack_o <= 1'b0;
                    if (acc) begin
                        if (!wbs_we_i) begin
                            wbs_dat_o <= rdata;
                            wbs_ack_o <= 1'b1;
                            st        <= S_ACK;
                        end else begin
                            if (widx < 8'h20) begin
                                x_we <= 1'b1; x_addr <= widx[4:0]; x_data <= wbs_dat_i;
                            end else if (widx < 8'h40) begin
                                kv_we <= 1'b1; kv_sel <= 1'b0; kv_addr <= widx[4:0]; kv_data <= wbs_dat_i;
                            end else if (widx < 8'h60) begin
                                kv_we <= 1'b1; kv_sel <= 1'b1; kv_addr <= widx[4:0]; kv_data <= wbs_dat_i;
                            end else if (widx < 8'h80) begin
                                nw_we <= 1'b1; nw_sel <= 1'b0; nw_addr <= widx[4:0]; nw_data <= wbs_dat_i;
                            end else if (widx < 8'hA0) begin
                                nw_we <= 1'b1; nw_sel <= 1'b1; nw_addr <= widx[4:0]; nw_data <= wbs_dat_i;
                            end else if (widx < 8'hC0) begin
                                rp_we <= 1'b1; rp_addr <= widx[4:0]; rp_data <= wbs_dat_i;
                            end else begin
                                case (widx)
                                    8'hC0: begin
                                        sc_we <= 1'b1; sc_data <= wbs_dat_i;
                                    end
                                    8'hC1: begin
                                        if (wbs_dat_i[0]) begin
                                            start <= 1'b1;
                                            done_sticky <= 1'b0;
                                        end
                                    end
                                    8'hC2: w_lo <= wbs_dat_i;
                                    8'hC3: w_hi <= wbs_dat_i;
                                    8'hC4: begin
                                        w_scale   <= wbs_dat_i[0];
                                        w_last    <= wbs_dat_i[1];
                                        w_data    <= {w_hi, w_lo};
                                        w_pending <= 1'b1;
                                        st        <= S_WWAIT;
                                    end
                                    default: ;
                                endcase
                            end
                            if (widx != 8'hC4) begin
                                wbs_ack_o <= 1'b1;
                                st        <= S_ACK;
                            end
                        end
                    end
                end

                S_WWAIT: begin
                    if (w_pending && w_ready) begin
                        w_pending <= 1'b0;
                        wbs_ack_o <= 1'b1;
                        st        <= S_ACK;
                    end
                end

                S_ACK: begin
                    wbs_ack_o <= 1'b1;
                    if (!acc) begin
                        wbs_ack_o <= 1'b0;
                        st        <= S_IDLE;
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
