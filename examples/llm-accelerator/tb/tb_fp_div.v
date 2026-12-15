// Drives one division at a time: present the vector, pulse start, wait for done, dump the result. The
// dump therefore has one line per vector, in order (no pipeline offset to search for).
`timescale 1ns/1ps
module tb_fp_div;
    reg clk = 0, rst = 1;
    reg [31:0] a = 0, b = 0;
    reg start = 0;
    wire [31:0] y;
    wire done;
    reg [63:0] v [0:`NVEC-1];
    integer i, fd;

    fp_div u_div (.clk(clk), .rst(rst), .start(start), .a(a), .b(b), .done(done), .y(y));
    always #5 clk = ~clk;

    initial begin
        $readmemh("vec.hex", v);
        fd = $fopen("dump.hex", "w");
        @(negedge clk); #1; rst = 0;
        for (i = 0; i < `NVEC; i = i + 1) begin
            a = v[i][63:32];
            b = v[i][31:0];
            start = 1;
            @(negedge clk); #1; start = 0;
            while (!done) @(negedge clk);
            #1 $fdisplay(fd, "%h", y);
        end
        $fclose(fd);
        $display("DONE %0d", `NVEC);
        $finish;
    end
endmodule
