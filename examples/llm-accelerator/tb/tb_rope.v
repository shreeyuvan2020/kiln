// Loads 32 x values and a 32-word cos/sin table, runs rope once, writes the 32 outputs as hex.
//   vvp tb.vvp +x=x.hex +t=tab.hex +y=y.hex
`timescale 1ns / 1ps
module tb_rope;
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

    reg [1023:0] xf, tf, yf;
    reg [31:0] v;
    integer f, i, n, cyc;

    initial begin
        if (!$value$plusargs("x=%s", xf)) xf = "x.hex";
        if (!$value$plusargs("t=%s", tf)) tf = "tab.hex";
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

        f = $fopen(tf, "r");
        for (i = 0; i < 32; i = i + 1) begin
            $fscanf(f, "%h\n", v);
            t_we = 1; t_addr = i[4:0]; t_data = v;
            @(negedge clk);
        end
        t_we = 0; $fclose(f);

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
        $display("rope: %0d outputs in %0d cycles", n, cyc);
        $finish;
    end
endmodule
