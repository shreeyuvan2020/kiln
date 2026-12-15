// Drives llm_accel from files written by check_qmv.py: aq.hex (20 words), ad.hex (5 words) and w.hex
// (5 beats per block, 72-bit words: bit 64 = w_scale, bit 65 = w_last). One start per row; the row's
// result is dumped per line in dump.hex.
`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, start = 0;
    reg w_valid = 0, w_scale = 0, w_last = 0;
    reg [63:0] w_data = 0;
    reg a_we = 0, s_we = 0;
    reg [4:0]  a_addr = 0;
    reg [63:0] a_data = 0;
    reg [2:0]  s_addr = 0;
    reg [15:0] s_data = 0;
    reg r_we = 0;
    reg [4:0] r_addr = 0;
    reg [31:0] r_wdata = 0;
    reg [4:0] r_sel = 0;
    wire y_valid;
    wire w_ready;
    wire [31:0] y;

    reg [71:0] wv [0:`NROW*5*`NBLK-1];
    reg [63:0] av [0:19];
    reg [15:0] sv [0:4];
    reg [31:0] rv [0:31];

    integer i, k, fd, guard;

    llm_accel dut (.clk(clk), .rst(rst), .start(start),
                   .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
                   .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
                   .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
                   .r_we(r_we), .r_addr(r_addr), .r_wdata(r_wdata), .r_sel(r_sel),
                   .w_ready(w_ready), .y_valid(y_valid), .y(y));

    always #5 clk = ~clk;

    initial begin
        $readmemh("w.hex", wv);
        $readmemh("aq.hex", av);
        $readmemh("ad.hex", sv);
        $readmemh("r.hex", rv);
        fd = $fopen("dump.hex", "w");
        @(negedge clk); #1; rst = 0;

        for (i = 0; i < 20; i = i + 1) begin
            a_we = 1; a_addr = i[4:0]; a_data = av[i];
            @(negedge clk);
        end
        a_we = 0;
        for (i = 0; i < 5; i = i + 1) begin
            s_we = 1; s_addr = i[2:0]; s_data = sv[i];
            @(negedge clk);
        end
        s_we = 0;
        for (i = 0; i < 32; i = i + 1) begin
            r_we = 1; r_addr = i[4:0]; r_wdata = rv[i];
            @(negedge clk);
        end
        r_we = 0;

        for (k = 0; k < `NROW; k = k + 1) begin
            r_sel = k[4:0];
            start = 1;
            @(negedge clk); #1; start = 0;
            for (i = 0; i < 5*`NBLK; i = i + 1) begin
                @(negedge clk);
                while (!w_ready) @(negedge clk);   // hold the beat until the engine takes it
                w_valid = 1;
                w_data  = wv[k*5*`NBLK+i][63:0];
                w_scale = wv[k*5*`NBLK+i][64];
                w_last  = wv[k*5*`NBLK+i][65];
                @(negedge clk);
                w_valid = 0; w_scale = 0; w_last = 0;
            end
            guard = 0;
            while (!y_valid) begin
                @(negedge clk);
                guard = guard + 1;
                if (guard > 100) begin
                    $display("FAIL timeout on row %0d", k);
                    $finish;
                end
            end
            $fdisplay(fd, "%08x", y);
        end
        $fclose(fd);
        $display("PASS %0d rows", `NROW);
        $finish;
    end
endmodule
