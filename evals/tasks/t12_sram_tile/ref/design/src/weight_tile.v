module weight_tile (
    input  wire        clk,
    input  wire        wr_en,
    input  wire [7:0]  wr_addr,
    input  wire [31:0] wr_data,
    input  wire        rd_en,
    input  wire [7:0]  rd_addr,
    output reg  [31:0] rd_data,
    output reg         rd_valid
);
    wire [31:0] q1;
    sky130_sram_1kbyte_1rw1r_32x256_8 u_ram (
        .clk0(clk), .csb0(~wr_en), .web0(~wr_en), .wmask0(4'hf), .addr0(wr_addr), .din0(wr_data), .dout0(),
        .clk1(clk), .csb1(~rd_en), .addr1(rd_addr), .dout1(q1));
    reg v1;
    always @(posedge clk) begin
        v1 <= rd_en;           // the macro registers the address at this edge and drives dout1 after the next falling edge
        rd_valid <= v1;
        rd_data <= q1;         // captured one edge later: two cycles after the request
    end
endmodule
