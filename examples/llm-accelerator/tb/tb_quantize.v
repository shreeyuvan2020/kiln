// Loads 32 floats, quantises them to one Q8_0 block, writes the scale then the four words.
//   vvp tb.vvp +x=x.hex +o=out.hex
`timescale 1ns / 1ps
module tb_quantize;
    reg clk = 0, rst = 1, start = 0;
    reg x_we = 0;
    reg [4:0] x_addr = 0;
    reg [31:0] x_data = 0;
    wire d_we, q_we, done;
    wire [15:0] d_data;
    wire [1:0] q_sel;
    wire [63:0] q_data;

    quantize dut (
        .clk(clk), .rst(rst), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .d_we(d_we), .d_data(d_data), .q_we(q_we), .q_sel(q_sel), .q_data(q_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] xv [0:31];
    reg [1023:0] xf, of_;
    reg [15:0] dv [0:0];
    reg [63:0] qv [0:3];
    integer i, got, cyc, f;

    initial begin
        if (!$value$plusargs("x=%s", xf)) xf = "x.hex";
        if (!$value$plusargs("o=%s", of_)) of_ = "o.hex";
        $readmemh(xf, xv);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < 32; i = i + 1) begin
            x_we = 1; x_addr = i[4:0]; x_data = xv[i];
            @(negedge clk);
        end
        x_we = 0;

        start = 1;
        @(negedge clk);
        start = 0;

        got = 0;
        cyc = 0;
        while (got < 5 && cyc < 20000) begin
            @(negedge clk);
            cyc = cyc + 1;
            if (d_we) begin dv[0] = d_data; got = got + 1; end
            if (q_we) begin qv[q_sel] = q_data; got = got + 1; end
        end
        f = $fopen(of_, "w");
        $fdisplay(f, "%04x", dv[0]);
        for (i = 0; i < 4; i = i + 1) $fdisplay(f, "%016x", qv[i]);
        $fclose(f);
        $display("quantize: %0d of 5 outputs in %0d cycles", got, cyc);
        $finish;
    end
endmodule
