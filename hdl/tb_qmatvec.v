// Runs one weight matmul from make_test_vectors(activations="q8_0") through qmatvec and writes
// every output (position-major, as float32 hex) for compare_vectors. Plusargs (values come from
// an entry of vectors/manifest.json "matmuls"):
//   +ROWS=<rows> +NB=<blocks> +T=<positions>
//   +WD=<weight>.d.hex +WQS=<weight>.qs.hex +AD=<input>.d.hex +AQS=<input>.qs.hex +OUT=<dump>/<stage>.hex
// Compile with -P tb_qmatvec.W_BITS=8 (iverilog) / -generic_top W_BITS=8 (xelab) for Q8_0 weights.
`timescale 1ns/1ps
module tb_qmatvec;
    parameter W_BITS = 4;
    parameter MAX_W  = 1 << 20;   // weight blocks held in memory
    parameter MAX_A  = 1 << 14;   // activation blocks (positions x blocks)

    reg clk = 0;
    always #2 clk = ~clk;
    reg rst = 1;

    reg                 a_we = 0, w_valid = 0, w_last = 0;
    reg  [7:0]          a_addr = 0;
    reg  [15:0]         a_d = 0, w_d = 0;
    reg  [255:0]        a_qs = 0;
    reg  [32*W_BITS-1:0] w_qs = 0;
    wire                y_valid;
    wire [31:0]         y;

    qmatvec #(.W_BITS(W_BITS)) dut (
        .clk(clk), .rst(rst), .a_we(a_we), .a_addr(a_addr), .a_d(a_d), .a_qs(a_qs),
        .w_valid(w_valid), .w_last(w_last), .w_d(w_d), .w_qs(w_qs), .y_valid(y_valid), .y(y)
    );

    reg [15:0]          wd  [0:MAX_W-1];
    reg [32*W_BITS-1:0] wqs [0:MAX_W-1];
    reg [15:0]          ad  [0:MAX_A-1];
    reg [255:0]         aqs [0:MAX_A-1];
    reg [8*512-1:0]     fn;
    integer rows, nb, npos, t, r, b, fout, outputs, cycles;

    task need(input [8*16-1:0] key, input ok);
        if (!ok) begin
            $display("FAIL: missing plusarg %0s", key);
            $finish;
        end
    endtask

    initial begin
        need("ROWS", $value$plusargs("ROWS=%d", rows));
        need("NB",   $value$plusargs("NB=%d", nb));
        need("T",    $value$plusargs("T=%d", npos));
        need("WD",   $value$plusargs("WD=%s", fn));  $readmemh(fn, wd,  0, rows * nb - 1);
        need("WQS",  $value$plusargs("WQS=%s", fn)); $readmemh(fn, wqs, 0, rows * nb - 1);
        need("AD",   $value$plusargs("AD=%s", fn));  $readmemh(fn, ad,  0, npos * nb - 1);
        need("AQS",  $value$plusargs("AQS=%s", fn)); $readmemh(fn, aqs, 0, npos * nb - 1);
        need("OUT",  $value$plusargs("OUT=%s", fn));
        fout = $fopen(fn, "w");
        if (fout == 0) begin
            $display("FAIL: cannot open %0s", fn);
            $finish;
        end
        if (nb > 256 || rows * nb > MAX_W || npos * nb > MAX_A) begin
            $display("FAIL: matrix larger than the testbench memories");
            $finish;
        end

        repeat (3) @(negedge clk);
        rst = 0;
        for (t = 0; t < npos; t = t + 1) begin
            for (b = 0; b < nb; b = b + 1) begin          // load this position's activations
                @(negedge clk);
                a_we = 1; a_addr = b; a_d = ad[t * nb + b]; a_qs = aqs[t * nb + b];
            end
            @(negedge clk);
            a_we = 0;
            for (r = 0; r < rows; r = r + 1)               // stream the whole matrix
                for (b = 0; b < nb; b = b + 1) begin
                    w_valid = 1; w_last = (b == nb - 1);
                    w_d = wd[r * nb + b]; w_qs = wqs[r * nb + b];
                    @(negedge clk);
                end
            w_valid = 0; w_last = 0;
        end
        cycles = 0;
        while (outputs < rows * npos && cycles < 100) begin
            @(negedge clk);
            cycles = cycles + 1;
        end
        $fclose(fout);
        if (outputs == rows * npos) $display("DONE: wrote %0d outputs", outputs);
        else $display("FAIL: got %0d of %0d outputs", outputs, rows * npos);
        $finish;
    end

    initial outputs = 0;
    always @(posedge clk)
        if (y_valid) begin
            $fwrite(fout, "%08h\n", y);
            outputs = outputs + 1;
        end
endmodule
