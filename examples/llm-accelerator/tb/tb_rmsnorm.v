// Loads 32 x values, 32 weights and one eps, runs rmsnorm once, writes the 32 outputs as hex.
//   vvp tb.vvp +x=x.hex +w=w.hex +e=eps.hex +y=y.hex
`timescale 1ns / 1ps
module tb_rmsnorm;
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

    reg [1023:0] xf, wf, ef, yf;
    reg [31:0] v;
    integer f, i, n, cyc;

    initial begin
        if (!$value$plusargs("x=%s", xf)) xf = "x.hex";
        if (!$value$plusargs("w=%s", wf)) wf = "w.hex";
        if (!$value$plusargs("e=%s", ef)) ef = "eps.hex";
        if (!$value$plusargs("y=%s", yf)) yf = "y.hex";

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        f = $fopen(xf, "r");
        for (i = 0; i < 32; i = i + 1) begin
            $fscanf(f, "%h\n", v);
            x_we = 1; x_addr = i[4:0]; x_data = v;
            @(negedge clk);
        end
        x_we = 0; $fclose(f);

        f = $fopen(wf, "r");
        for (i = 0; i < 32; i = i + 1) begin
            $fscanf(f, "%h\n", v);
            w_we = 1; w_addr = i[4:0]; w_data = v;
            @(negedge clk);
        end
        w_we = 0; $fclose(f);

        f = $fopen(ef, "r");
        $fscanf(f, "%h\n", v);
        eps_we = 1; eps_data = v;
        @(negedge clk);
        eps_we = 0;
        $fclose(f);

        start = 1;
        @(negedge clk);
        start = 0;

        f = $fopen(yf, "w");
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
        $fclose(f);
        $display("rmsnorm: %0d outputs in %0d cycles, done=%0d", n, cyc, done);
        $finish;
    end
endmodule
