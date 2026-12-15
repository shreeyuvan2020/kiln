// Plays host to matvec_block: loads the activation (position 0), answers every row request with that
// row's scale and four weight words, and writes the 32 results.
//   vvp tb.vvp +a=L0.attn_norm.hex +q=blk.0.attn_q.weight.qs.hex +d=...d.hex +o=L0.q_proj.hex
`timescale 1ns / 1ps
module tb_matvec;
    reg clk = 0, rst = 1, start = 0;
    reg a_we = 0, resid_we = 0;
    reg [4:0] a_addr = 0, resid_addr = 0;
    reg [31:0] a_data = 0, resid_data = 0;
    reg resid_en = 0;
    reg w_valid = 0, w_scale = 0, w_last = 0;
    reg [63:0] w_data = 0;
    wire row_req, y_valid, done;
    wire [4:0] row_idx, y_addr;
    wire [31:0] y_data;

    matvec_block dut (
        .clk(clk), .rst(rst), .start(start),
        .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
        .resid_we(resid_we), .resid_addr(resid_addr), .resid_data(resid_data), .resid_en(resid_en),
        .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .y_valid(y_valid), .y_addr(y_addr), .y_data(y_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0]  av [0:63];
    reg [255:0] wq [0:31];
    reg [15:0]  wd [0:31];
    reg [1023:0] af, qf, df, of_;
    integer i, b, r, got, guard, rows_done, f;

    initial begin
        if (!$value$plusargs("a=%s", af)) af = "../../vectors/L0.attn_norm.hex";
        if (!$value$plusargs("q=%s", qf)) qf = "../../vectors/weights/blk.0.attn_q.weight.qs.hex";
        if (!$value$plusargs("d=%s", df)) df = "../../vectors/weights/blk.0.attn_q.weight.d.hex";
        if (!$value$plusargs("o=%s", of_)) of_ = "L0.q_proj.hex";
        $readmemh(af, av);
        $readmemh(qf, wq);
        $readmemh(df, wd);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < 32; i = i + 1) begin      // position 0's activation row
            a_we = 1; a_addr = i[4:0]; a_data = av[i];
            @(negedge clk);
        end
        a_we = 0;

        start = 1;
        @(negedge clk);
        start = 0;

        f = $fopen(of_, "w");
        got = 0;
        r = 0;
        guard = 0;
        rows_done = 0;
        while (got < 32 && guard < 200000) begin
            @(negedge clk);
            guard = guard + 1;
            if (row_req && row_idx == rows_done[4:0]) begin
                for (b = 0; b < 5; b = b + 1) begin
                    @(negedge clk);
                    while (!dut.u_qmv.w_ready) @(negedge clk);
                    w_valid = 1;
                    if (b == 0) begin
                        w_scale = 1; w_last = 0; w_data = {48'd0, wd[row_idx]};
                    end else begin
                        w_scale = 0; w_last = (b == 4); w_data = wq[row_idx][64*(b-1) +: 64];
                    end
                    @(negedge clk);
                    w_valid = 0;
                end
                w_valid = 0; w_scale = 0; w_last = 0;
                rows_done = rows_done + 1;
            end
            if (y_valid) begin
                $fdisplay(f, "%08x", y_data);
                got = got + 1;
            end
        end
        $fclose(f);
        if (got == 32) $display("PASS matvec_block wrote %0d rows", got);
        else           $display("FAIL matvec_block wrote %0d of 32 rows", got);
        $finish;
    end
endmodule
