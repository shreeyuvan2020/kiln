// Caravel / chipIgnite user_project_wrapper: the fixed 38-GPIO pinout and wishbone slave around
// llm_layer. The management SoC drives the layer through wishbone_bridge (see its address map);
// GPIO 0..7 show status (phase, done, row_req, w_ready, w_valid) and GPIO 8..37 are inputs, the
// logic analyzer and analog pins are unused, and user_irq[0] is the sticky done interrupt.
// Runs on wb_clk_i; signoff is at 10 MHz.
`default_nettype none
module user_project_wrapper #(
    parameter BITS = 32
) (
`ifdef USE_POWER_PINS
    inout vdda1,
    inout vdda2,
    inout vssa1,
    inout vssa2,
    inout vccd1,
    inout vccd2,
    inout vssd1,
    inout vssd2,
`endif
    // Wishbone slave ports
    input  wire        wb_clk_i,
    input  wire        wb_rst_i,
    input  wire        wbs_stb_i,
    input  wire        wbs_cyc_i,
    input  wire        wbs_we_i,
    input  wire [3:0]  wbs_sel_i,
    input  wire [31:0] wbs_dat_i,
    input  wire [31:0] wbs_adr_i,
    output wire        wbs_ack_o,
    output wire [31:0] wbs_dat_o,

    // Logic analyzer signals
    input  wire [127:0] la_data_in,
    output wire [127:0] la_data_out,
    input  wire [127:0] la_oenb,

    // IOs
    input  wire [37:0] io_in,
    output wire [37:0] io_out,
    output wire [37:0] io_oeb,

    // Analog (direct connection to GPIO pads)
    inout  wire [28:0] analog_io,

    // Independent clock
    input  wire        user_clock2,

    // User maskable interrupt signals
    output wire [2:0]  user_irq
);
    wire        start;
    wire        x_we, kv_we, kv_sel, nw_we, nw_sel, rp_we, sc_we;
    wire [4:0]  x_addr, kv_addr, nw_addr, rp_addr;
    wire [31:0] x_data, kv_data, nw_data, rp_data, sc_data;
    wire [3:0]  phase;
    wire        row_req;
    wire [4:0]  row_idx;
    wire        w_valid, w_scale, w_last, w_ready;
    wire [63:0] w_data;
    wire        y_valid;
    wire [4:0]  y_addr;
    wire [31:0] y_data;
    wire        done;
    wire        irq;

    wishbone_bridge u_bridge (
        .wb_clk_i(wb_clk_i), .wb_rst_i(wb_rst_i),
        .wbs_stb_i(wbs_stb_i), .wbs_cyc_i(wbs_cyc_i), .wbs_we_i(wbs_we_i),
        .wbs_sel_i(wbs_sel_i), .wbs_dat_i(wbs_dat_i), .wbs_adr_i(wbs_adr_i),
        .wbs_ack_o(wbs_ack_o), .wbs_dat_o(wbs_dat_o),
        .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .kv_we(kv_we), .kv_sel(kv_sel), .kv_addr(kv_addr), .kv_data(kv_data),
        .nw_we(nw_we), .nw_sel(nw_sel), .nw_addr(nw_addr), .nw_data(nw_data),
        .rp_we(rp_we), .rp_addr(rp_addr), .rp_data(rp_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .phase(phase), .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data), .w_ready(w_ready),
        .y_valid(y_valid), .y_addr(y_addr), .y_data(y_data), .done(done), .irq(irq)
    );

    llm_layer u_layer (
        .clk(wb_clk_i), .rst(wb_rst_i), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .kv_we(kv_we), .kv_sel(kv_sel), .kv_addr(kv_addr), .kv_data(kv_data),
        .nw_we(nw_we), .nw_sel(nw_sel), .nw_addr(nw_addr), .nw_data(nw_data),
        .rp_we(rp_we), .rp_addr(rp_addr), .rp_data(rp_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .phase(phase), .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data), .w_ready(w_ready),
        .y_valid(y_valid), .y_addr(y_addr), .y_data(y_data), .done(done)
    );

    assign la_data_out = 128'd0;
    assign user_irq    = {2'b00, irq};
    assign io_out      = {30'd0, phase, irq, row_req, w_ready, w_valid};
    assign io_oeb      = {30'h3FFFFFFF, 8'h00};
endmodule
`default_nettype wire
