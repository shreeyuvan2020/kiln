// TODO: implement. See the task description.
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
    always @(posedge clk) begin rd_data <= 32'd0; rd_valid <= 1'b0; end
endmodule
