// The residual add of layer 0, checked by compare_vectors: resid_attn = embd + attn_out, one fp_add
// per element, 2 positions x 32 values. Dumps build/sim/L0.resid_attn.hex.
`timescale 1ns/1ps
module tb_resid;
    reg clk = 0, rst = 1;
    reg [31:0] a = 0, b = 0;
    wire [31:0] y;

    reg [31:0] va [0:63];
    reg [31:0] vb [0:63];
    integer i, fd;

    fp_add u_add (.clk(clk), .rst(rst), .a(a), .b(b), .y(y));
    always #5 clk = ~clk;

    initial begin
        $readmemh("../../vectors/embd.hex", va);
        $readmemh("../../vectors/L0.attn_out.hex", vb);
        fd = $fopen("L0.resid_attn.hex", "w");
        @(negedge clk); #1; rst = 0;
        for (i = 0; i < 64; i = i + 1) begin
            a = va[i];
            b = vb[i];
            @(posedge clk); #1;
            $fdisplay(fd, "%08x", y);
            @(negedge clk); #1;
        end
        $fclose(fd);
        $display("PASS dumped 2 x 32 resid_attn results");
        $finish;
    end
endmodule
