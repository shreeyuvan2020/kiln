// ChipIgnite user_project_wrapper around llm_layer.
//
// Gives the layer top the slot's required module name and die box (2920 x 3520 um) so
// shuttle_check passes die_size and top_module. The core stays the 2357 x 2368 um footprint
// (CORE_AREA in fpga.json) the design closed 10 MHz timing in. It is not yet a Caravel user
// project: the streaming interface is brought out as top-level ports, with no 38-GPIO pinout,
// wishbone/SPI bridge, pad ring or seal ring.
module user_project_wrapper (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        x_we,
    input  wire [4:0]  x_addr,
    input  wire [31:0] x_data,
    input  wire        kv_we,
    input  wire        kv_sel,
    input  wire [4:0]  kv_addr,
    input  wire [31:0] kv_data,
    input  wire        nw_we,
    input  wire        nw_sel,
    input  wire [4:0]  nw_addr,
    input  wire [31:0] nw_data,
    input  wire        rp_we,
    input  wire [4:0]  rp_addr,
    input  wire [31:0] rp_data,
    input  wire        sc_we,
    input  wire [31:0] sc_data,
    output wire [3:0]  phase,
    output wire        row_req,
    output wire [4:0]  row_idx,
    input  wire        w_valid,
    input  wire        w_scale,
    input  wire        w_last,
    input  wire [63:0] w_data,
    output wire        y_valid,
    output wire [4:0]  y_addr,
    output wire [31:0] y_data,
    output wire        done
);
    llm_layer u_layer (
        .clk(clk), .rst(rst), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .kv_we(kv_we), .kv_sel(kv_sel), .kv_addr(kv_addr), .kv_data(kv_data),
        .nw_we(nw_we), .nw_sel(nw_sel), .nw_addr(nw_addr), .nw_data(nw_data),
        .rp_we(rp_we), .rp_addr(rp_addr), .rp_data(rp_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .phase(phase), .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .y_valid(y_valid), .y_addr(y_addr), .y_data(y_data), .done(done)
    );
endmodule
