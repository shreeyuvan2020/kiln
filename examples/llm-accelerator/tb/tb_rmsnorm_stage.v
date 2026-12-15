// Layer 0's attention RMSNorm through rmsnorm.v, scored by kiln's compare_vectors: loads position 0's
// embedding row (vectors/embd.hex), the model's attn_norm weight and epsilon, and dumps the 32 outputs
// as L0.attn_norm.hex in the simulator's build/sim directory.
`timescale 1ns/1ps
module tb_norm;
    reg clk = 0, rst = 1, start = 0;
    reg x_we = 0, w_we = 0, eps_we = 0;
    reg [4:0] x_addr = 0, w_addr = 0;
    reg [31:0] x_data = 0, w_data = 0, eps_data = 0;
    wire y_we, done;
    wire [4:0] y_addr;
    wire [31:0] y_data;

    rmsnorm dut (
        .clk(clk), .rst(rst), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .w_we(w_we), .w_addr(w_addr), .w_data(w_data),
        .eps_we(eps_we), .eps_data(eps_data),
        .y_we(y_we), .y_addr(y_addr), .y_data(y_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] embd [0:1023];           // n_tokens rows of 32
    reg [31:0] wv [0:31];
    reg [31:0] epsv [0:0];
    integer i, n, cyc, p, total, f;

    initial begin
        $readmemh("../../vectors/embd.hex", embd);
        $readmemh("../../vectors/L0.attn_norm.w.hex", wv);
        $readmemh("../../vectors/rms_eps.hex", epsv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < 32; i = i + 1) begin
            x_we = 1; x_addr = i[4:0]; x_data = embd[i];
            @(negedge clk);
        end
        x_we = 0;
        for (i = 0; i < 32; i = i + 1) begin
            w_we = 1; w_addr = i[4:0]; w_data = wv[i];
            @(negedge clk);
        end
        w_we = 0;
        eps_we = 1; eps_data = epsv[0];
        @(negedge clk);
        eps_we = 0;

        f = $fopen("L0.attn_norm.hex", "w");
        total = 0;
        for (p = 0; p < 2; p = p + 1) begin
            for (i = 0; i < 32; i = i + 1) begin
                x_we = 1; x_addr = i[4:0]; x_data = embd[p * 32 + i];
                @(negedge clk);
            end
            x_we = 0;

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
        if (total == 64) $display("PASS rmsnorm wrote %0d values", total);
        else             $display("FAIL rmsnorm wrote %0d of 64 values", total);
        $finish;
    end
endmodule
