// Plays host to llm_layer for position 1 of mini32: loads the state the layer cannot know (its input
// row, position 0's roped k and its v, both norm weight vectors, the RoPE table for this position and
// the attention scale), answers every row request from the tensor `phase` names, and writes the 32
// outputs.
`timescale 1ns / 1ps
module tb_layer;
    reg clk = 0, rst = 1, start = 0;
    reg x_we = 0, kv_we = 0, kv_sel = 0, nw_we = 0, nw_sel = 0, rp_we = 0, sc_we = 0;
    reg [4:0] x_addr = 0, kv_addr = 0, nw_addr = 0, rp_addr = 0;
    reg [31:0] x_data = 0, kv_data = 0, nw_data = 0, rp_data = 0, sc_data = 0;
    reg w_valid = 0, w_scale = 0, w_last = 0;
    reg [63:0] w_data = 0;
    wire [3:0] phase;
    wire row_req;
    wire [4:0] row_idx;
    wire y_valid, done;
    wire [4:0] y_addr;
    wire [31:0] y_data;

    llm_layer dut (
        .clk(clk), .rst(rst), .start(start),
        .x_we(x_we), .x_addr(x_addr), .x_data(x_data),
        .kv_we(kv_we), .kv_sel(kv_sel), .kv_addr(kv_addr), .kv_data(kv_data),
        .nw_we(nw_we), .nw_sel(nw_sel), .nw_addr(nw_addr), .nw_data(nw_data),
        .rp_we(rp_we), .rp_addr(rp_addr), .rp_data(rp_data),
        .sc_we(sc_we), .sc_data(sc_data),
        .phase(phase), .row_req(row_req), .row_idx(row_idx),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .y_valid(y_valid), .y_addr(y_addr), .y_data(y_data), .done(done)
    );

    always #5 clk = ~clk;

    reg [31:0] embd [0:63];
    reg [31:0] krope [0:63], vproj [0:63];
    reg [31:0] nwa [0:31], nwf [0:31];
    reg [31:0] rcos [0:15], rsin [0:15];
    reg [255:0] wq [0:223];         // seven tensors, 32 rows each, flat
    reg [15:0]  wd [0:223];
    reg [1023:0] of_;
    reg [31:0] tab [0:31];
    integer i, b, p, got, guard, rows_done, f;

    initial begin
        if (!$value$plusargs("o=%s", of_)) of_ = "L0.out_layer.hex";
        $readmemh("../../vectors/embd.hex", embd);
        $readmemh("../../vectors/L0.k_rope.hex", krope);
        $readmemh("../../vectors/L0.v_proj.hex", vproj);
        $readmemh("../../vectors/L0.attn_norm.w.hex", nwa);
        $readmemh("../../vectors/L0.ffn_norm.w.hex", nwf);
        $readmemh("../../vectors/rope_cos.hex", rcos);
        $readmemh("../../vectors/rope_sin.hex", rsin);
        $readmemh("../../vectors/weights/blk.0.attn_q.weight.qs.hex", wq, 0, 31);
        $readmemh("../../vectors/weights/blk.0.attn_q.weight.d.hex", wd, 0, 31);
        $readmemh("../../vectors/weights/blk.0.attn_k.weight.qs.hex", wq, 32, 63);
        $readmemh("../../vectors/weights/blk.0.attn_k.weight.d.hex", wd, 32, 63);
        $readmemh("../../vectors/weights/blk.0.attn_v.weight.qs.hex", wq, 64, 95);
        $readmemh("../../vectors/weights/blk.0.attn_v.weight.d.hex", wd, 64, 95);
        $readmemh("../../vectors/weights/blk.0.attn_output.weight.qs.hex", wq, 96, 127);
        $readmemh("../../vectors/weights/blk.0.attn_output.weight.d.hex", wd, 96, 127);
        $readmemh("../../vectors/weights/blk.0.ffn_gate.weight.qs.hex", wq, 128, 159);
        $readmemh("../../vectors/weights/blk.0.ffn_gate.weight.d.hex", wd, 128, 159);
        $readmemh("../../vectors/weights/blk.0.ffn_up.weight.qs.hex", wq, 160, 191);
        $readmemh("../../vectors/weights/blk.0.ffn_up.weight.d.hex", wd, 160, 191);
        $readmemh("../../vectors/weights/blk.0.ffn_down.weight.qs.hex", wq, 192, 223);
        $readmemh("../../vectors/weights/blk.0.ffn_down.weight.d.hex", wd, 192, 223);

        repeat (3) @(negedge clk);
        rst = 0;
        @(negedge clk);

        for (i = 0; i < 32; i = i + 1) begin      // position 1's embedding row
            x_we = 1; x_addr = i[4:0]; x_data = embd[32 + i];
            @(negedge clk);
        end
        x_we = 0;
        for (i = 0; i < 32; i = i + 1) begin      // position 0's roped k and its v
            kv_we = 1; kv_sel = 0; kv_addr = i[4:0]; kv_data = krope[i];
            @(negedge clk);
            kv_sel = 1; kv_data = vproj[i];
            @(negedge clk);
        end
        kv_we = 0;
        for (i = 0; i < 32; i = i + 1) begin
            nw_we = 1; nw_sel = 0; nw_addr = i[4:0]; nw_data = nwa[i];
            @(negedge clk);
            nw_sel = 1; nw_data = nwf[i];
            @(negedge clk);
        end
        nw_we = 0;
        for (i = 0; i < 8; i = i + 1) begin       // position 1's table, duplicated per head
            tab[i] = rcos[8 + i];  tab[8 + i] = rcos[8 + i];
            tab[16 + i] = rsin[8 + i]; tab[24 + i] = rsin[8 + i];
        end
        for (i = 0; i < 32; i = i + 1) begin
            rp_we = 1; rp_addr = i[4:0]; rp_data = tab[i];
            @(negedge clk);
        end
        rp_we = 0;
        sc_we = 1; sc_data = 32'h3e800000;        // 0.25 = 1/sqrt(16)
        @(negedge clk);
        sc_we = 0;

        start = 1;
        @(negedge clk);
        start = 0;

        f = $fopen(of_, "w");
        got = 0;
        rows_done = 0;
        guard = 0;
        while (got < 32 && guard < 2000000) begin
            @(negedge clk);
            guard = guard + 1;
            if (row_req && row_idx == rows_done[4:0]) begin
                p = phase - 4'd1;                 // 0 q, 1 k, 2 v, 3 o, 4 gate, 5 up, 6 down
                for (b = 0; b < 5; b = b + 1) begin
                    @(negedge clk);
                    while (!dut.u_mv.u_qmv.w_ready) @(negedge clk);
                    w_valid = 1;
                    if (b == 0) begin
                        w_scale = 1; w_last = 0; w_data = {48'd0, wd[p*32 + row_idx]};
                    end else begin
                        w_scale = 0; w_last = (b == 4); w_data = wq[p*32 + row_idx][64*(b-1) +: 64];
                    end
                    @(negedge clk);
                    w_valid = 0;
                end
                w_valid = 0; w_scale = 0; w_last = 0;
                rows_done = rows_done + 1;
                if (rows_done == 32) rows_done = 0;
            end
            if (dut.st == 5'd17 && dut.i == 6'd0 && dut.r == 5'd0)
                $display("STEP %0d h0=%h q0=%h o0=%h t0=%h x0=%h", dut.step, dut.h[0], dut.q[0], dut.o[0], dut.t[0], dut.x[0]);
            if (y_valid) begin
                $fdisplay(f, "%08x", y_data);
                got = got + 1;
            end
        end
        $fclose(f);
        if (got == 32) $display("PASS llm_layer wrote %0d outputs in %0d cycles", got, guard);
        else           $display("FAIL llm_layer wrote %0d of 32 outputs", got);
        $finish;
    end
endmodule
