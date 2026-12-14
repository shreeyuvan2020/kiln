// Drives one vector per cycle on the falling edge and dumps y after every rising edge. The compare
// script finds the pipeline latency from the data, so the design can change depth without touching this.
`timescale 1ns/1ps
module tb_fp_mul;
    reg clk = 0, rst = 0;
    reg [31:0] a = 0, b = 0;
    wire [31:0] y;
    reg [63:0] v [0:`NVEC-1];
    integer i, fd;

    fp_mul u_mul (.clk(clk), .rst(rst), .a(a), .b(b), .y(y));
    always #5 clk = ~clk;

    initial begin
        $readmemh("vec.hex", v);
        fd = $fopen("dump.hex", "w");
        @(negedge clk); #1;
        for (i = 0; i < `NVEC + 8; i = i + 1) begin     // 8 drain cycles so every latency fits
            a = (i < `NVEC) ? v[i][63:32] : 32'd0;
            b = (i < `NVEC) ? v[i][31:0] : 32'd0;
            @(posedge clk); #1;
            $fdisplay(fd, "%h", y);
            @(negedge clk); #1;
        end
        $fclose(fd);
        $display("DONE %0d", `NVEC);
        $finish;
    end
endmodule
