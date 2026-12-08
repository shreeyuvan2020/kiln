`timescale 1ns/1ps
module tb;
    reg clk = 0, wr_en = 0, rd_en = 0; reg [7:0] wr_addr = 0, rd_addr = 0; reg [31:0] wr_data = 0; wire [31:0] rd_data; wire rd_valid; integer errors = 0;
    weight_tile dut (.clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data), .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid));
    always #10 clk = ~clk;
    initial begin
        repeat (3) @(negedge clk);
        @(negedge clk); wr_en = 1; wr_addr = 8'd7;  wr_data = 32'hcafef00d;
        @(negedge clk);             wr_addr = 8'd200; wr_data = 32'h12345678;
        @(negedge clk); wr_en = 0;
        @(negedge clk); rd_en = 1; rd_addr = 8'd7;                       // cycle n
        @(negedge clk);             rd_addr = 8'd200;                    // cycle n+1
        @(negedge clk); rd_en = 0;                                       // cycle n+2: the first result
        if (rd_valid !== 1'b1 || rd_data !== 32'hcafef00d) begin errors = errors + 1; $display("FAIL: rd_valid=%b rd_data=%h expected cafef00d", rd_valid, rd_data); end
        @(negedge clk);                                                  // cycle n+3
        if (rd_valid !== 1'b1 || rd_data !== 32'h12345678) begin errors = errors + 1; $display("FAIL: rd_valid=%b rd_data=%h expected 12345678", rd_valid, rd_data); end
        @(negedge clk);
        if (rd_valid !== 1'b0) begin errors = errors + 1; $display("FAIL: rd_valid=%b after the last read", rd_valid); end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
