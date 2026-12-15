// Layer 0's RoPE through rope.v, scored by kiln's compare_vectors: for each position it loads the
// reference q_proj row (vectors/L0.q_proj.hex) and that position's cos/sin table, and dumps the 32
// rotated values per position as L0.q_rope.hex in the simulator's build/sim directory.
`timescale 1ns/1ps
module tb_rope_stage;
    reg clk = 0, rst = 1, start = 0;
    reg x_we = 0, t_we = 0;
    reg [4:0] x_addr = 0, t_addr = 0;
    reg [31:0] x_data = 0, t_data = 0;
    wire y_we, done;
    wire [4:0] y_addr;
    wire [31:0] y_data;

    rope dut (
        .clk(clk), .rst(rst), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .t_we(t_we), .t_addr(t_addr), .t_data(t_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] q [0:1023];              // n_tokens rows of 32
    reg [31:0] cosv [0:63], sinv [0:63];
    integer i, k, n, cyc, p, total, f;

    initial begin
        $readmemh("../../vectors/L0.q_proj.hex", q);
        $readmemh("../../vectors/rope_cos.hex", cosv);
        $readmemh("../../vectors/rope_sin.hex", sinv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        f = $fopen("L0.q_rope.hex", "w");
        total = 0;
        for (p = 0; p < 2; p = p + 1) begin
            for (i = 0; i < 32; i = i + 1) begin
                x_we = 1; x_addr = i[4:0]; x_data = q[p * 32 + i];
                @(negedge clk);
            end
            x_we = 0;
            // the unit's layout: cos for head 0 then head 1, then sin for head 0 then head 1
            for (k = 0; k < 8; k = k + 1) begin
                t_we = 1; t_addr = k[4:0]; t_data = cosv[p * 8 + k];
                @(negedge clk);
                t_addr = k[4:0] + 5'd8; t_data = cosv[p * 8 + k];
                @(negedge clk);
                t_addr = k[4:0] + 5'd16; t_data = sinv[p * 8 + k];
                @(negedge clk);
                t_addr = k[4:0] + 5'd24; t_data = sinv[p * 8 + k];
                @(negedge clk);
            end
            t_we = 0;

            start = 1;
            @(negedge clk);
            start = 0;

            n = 0;
            cyc = 0;
            while (n < 32 && cyc < 2000) begin
                @(negedge clk);
                cyc = cyc + 1;
                if (y_we) begin
                    $fdisplay(f, "%08x", y_data);
                    n = n + 1;
                end
            end
            total = total + n;
        end
        $fclose(f);
        if (total == 64) $display("PASS rope wrote %0d values", total);
        else             $display("FAIL rope wrote %0d of 64 values", total);
        $finish;
    end
endmodule
