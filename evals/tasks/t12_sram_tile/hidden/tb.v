`timescale 1ns/1ps
module tb;
    reg clk = 0, wr_en = 0, rd_en = 0; reg [7:0] wr_addr = 0, rd_addr = 0; reg [31:0] wr_data = 0; wire [31:0] rd_data; wire rd_valid;
    integer errors = 0, cyc = 0, i, s1 = 11, s2 = 29, nreads = 0;
    reg [31:0] shadow [0:255]; reg known [0:255];
    reg [31:0] want [0:3]; reg wv [0:3];            // the reads in flight: want[cyc % 4]
    reg [7:0] a; reg do_rd, do_wr;
    weight_tile dut (.clk(clk), .wr_en(wr_en), .wr_addr(wr_addr), .wr_data(wr_data), .rd_en(rd_en), .rd_addr(rd_addr), .rd_data(rd_data), .rd_valid(rd_valid));
    always #10 clk = ~clk;
    initial begin
        for (i = 0; i < 256; i = i + 1) known[i] = 0;
        for (i = 0; i < 4; i = i + 1) wv[i] = 0;
        repeat (3) @(negedge clk);
        // fill 64 words, then 600 cycles of random reads (every cycle if possible) and writes to other addresses
        for (cyc = 0; cyc < 700; cyc = cyc + 1) begin
            // check what this cycle shows: the request of two cycles ago
            if (cyc >= 2) begin
                if (wv[(cyc + 2) % 4]) begin
                    if (rd_valid !== 1'b1 || rd_data !== want[(cyc + 2) % 4]) begin
                        errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d rd_valid=%b rd_data=%h expected %h", cyc, rd_valid, rd_data, want[(cyc + 2) % 4]);
                    end
                end else if (rd_valid !== 1'b0) begin
                    errors = errors + 1; if (errors < 6) $display("FAIL: cycle %0d rd_valid=%b without a read two cycles earlier", cyc, rd_valid);
                end
            end
            do_wr = (cyc < 64) || ($urandom(s2) % 3 == 0);
            a = (cyc < 64) ? cyc[7:0] : $urandom(s1);
            wr_en = do_wr; wr_addr = a; wr_data = $urandom(s2) ^ (cyc * 32'h9e3779b1);
            if (do_wr) begin shadow[a] = wr_data; known[a] = 1; end
            do_rd = 0;
            if (cyc >= 64) begin
                rd_addr = $urandom(s1);
                do_rd = known[rd_addr] && !(do_wr && rd_addr == a) && ($urandom(s2) % 4 != 0);
            end
            rd_en = do_rd;
            wv[cyc % 4] = do_rd; want[cyc % 4] = do_rd ? shadow[rd_addr] : 32'hx;
            if (do_rd) nreads = nreads + 1;
            @(negedge clk);
        end
        if (nreads < 150) begin errors = errors + 1; $display("FAIL: testbench issued only %0d reads", nreads); end
        if (errors == 0) $display("PASS: all checks passed");
        $finish;
    end
endmodule
