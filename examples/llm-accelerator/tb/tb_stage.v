// One llama projection through the chip, scored by kiln's compare_vectors: streams layer 0's q_proj
// weights (vectors/weights/blk.0.attn_q.weight.*) against the Q8_0-quantised attention norm of each
// position and dumps the 2 x 32 results, position-major, as build/sim/L0.q_proj.hex.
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

    reg [255:0] wq [0:31];              // one Q8_0 block per row: element j at bits [8j+7:8j]
    reg [15:0]  wd [0:31];
    reg [255:0] aq_pos [0:1];
    reg [15:0]  ad_pos [0:1];

    integer p, r, b, fd, guard;

    llm_accel dut (.clk(clk), .rst(rst), .start(start),
                   .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
                   .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
                   .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
                   .r_we(r_we), .r_addr(r_addr), .r_wdata(r_wdata), .r_sel(r_sel),
                   .w_ready(w_ready), .y_valid(y_valid), .y(y));

    always #5 clk = ~clk;

    initial begin
        $readmemh("../../vectors/weights/blk.0.attn_q.weight.qs.hex", wq);
        $readmemh("../../vectors/weights/blk.0.attn_q.weight.d.hex", wd);
        $readmemh("../../vectors/L0.attn_norm.q8.qs.hex", aq_pos);
        $readmemh("../../vectors/L0.attn_norm.q8.d.hex", ad_pos);
        fd = $fopen("L0.q_proj.hex", "w");
        @(negedge clk); #1; rst = 0;

        for (p = 0; p < 2; p = p + 1) begin
            for (b = 0; b < 20; b = b + 1) begin
                a_we = 1; a_addr = b[4:0];
                a_data = (b < 4) ? aq_pos[p][64*b +: 64] : 64'd0;
                @(negedge clk);
            end
            a_we = 0;
            for (b = 0; b < 5; b = b + 1) begin
                s_we = 1; s_addr = b[2:0];
                s_data = (b == 0) ? ad_pos[p] : 16'd0;
                @(negedge clk);
            end
            s_we = 0;
            for (b = 0; b < 32; b = b + 1) begin      // a plain matvec: residual +0
                r_we = 1; r_addr = b[4:0]; r_wdata = 32'd0;
                @(negedge clk);
            end
            r_we = 0;

            for (r = 0; r < 32; r = r + 1) begin
                start = 1;
                @(negedge clk); #1; start = 0;
                // five beats: the scale, then four weight words; wait for ready before each one
                for (b = 0; b < 5; b = b + 1) begin
                    @(negedge clk);
                    while (!w_ready) @(negedge clk);
                    w_valid = 1;
                    if (b == 0) begin
                        w_scale = 1; w_last = 0; w_data = {48'd0, wd[r]};
                    end else begin
                        w_scale = 0; w_last = (b == 4); w_data = wq[r][64*(b-1) +: 64];
                    end
                    @(negedge clk);
                    w_valid = 0;                  // exactly one cycle per beat
                end
                w_valid = 0; w_scale = 0; w_last = 0;
                guard = 0;
                while (!y_valid) begin
                    @(negedge clk);
                    guard = guard + 1;
                    if (guard > 50) begin
                        $display("FAIL timeout at position %0d row %0d", p, r);
                        $finish;
                    end
                end
                $fdisplay(fd, "%08x", y);
            end
        end
        $fclose(fd);
        $display("PASS dumped 2 x 32 q_proj results");
        $finish;
    end
endmodule
