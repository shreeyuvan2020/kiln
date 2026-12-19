// Plays the Caravel management SoC to user_project_wrapper for position 1 of mini32: writes the
// layer's input buffers through the wishbone bridge, answers each row_req with five weight beats
// through the bridge's weight registers, waits for the sticky done status, and dumps the 32 results
// from the bridge's result buffer.
`timescale 1ns / 1ps
module tb_shuttle;
    localparam WB_BASE = 32'h3000_0000;
    localparam X_BASE  = WB_BASE | 32'h000;
    localparam K_BASE  = WB_BASE | 32'h080;
    localparam V_BASE  = WB_BASE | 32'h100;
    localparam NW0_BASE = WB_BASE | 32'h180;
    localparam NW1_BASE = WB_BASE | 32'h200;
    localparam RP_BASE = WB_BASE | 32'h280;
    localparam SC_ADDR = WB_BASE | 32'h300;
    localparam CTRL    = WB_BASE | 32'h304;
    localparam WLO     = WB_BASE | 32'h308;
    localparam WHI     = WB_BASE | 32'h30C;
    localparam WTRIG   = WB_BASE | 32'h310;
    localparam STATUS  = WB_BASE | 32'h314;
    localparam RES_BASE = WB_BASE | 32'h380;

    reg clk = 0, rst = 1;
    reg wbs_stb = 0, wbs_cyc = 0, wbs_we = 0;
    reg [3:0]  wbs_sel = 0;
    reg [31:0] wbs_dat = 0, wbs_adr = 0;
    wire       wbs_ack;
    wire [31:0] wbs_dat_o;
    wire [127:0] la_data_out;
    wire [37:0] io_out, io_oeb;
    wire [2:0]  user_irq;
    wire [28:0] analog_io;

    user_project_wrapper dut (
        .wb_clk_i(clk), .wb_rst_i(rst),
        .wbs_stb_i(wbs_stb), .wbs_cyc_i(wbs_cyc), .wbs_we_i(wbs_we),
        .wbs_sel_i(wbs_sel), .wbs_dat_i(wbs_dat), .wbs_adr_i(wbs_adr),
        .wbs_ack_o(wbs_ack), .wbs_dat_o(wbs_dat_o),
        .la_data_in(128'd0), .la_data_out(la_data_out), .la_oenb(128'hFFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF_FFFF),
        .io_in(38'd0), .io_out(io_out), .io_oeb(io_oeb),
        .analog_io(analog_io), .user_clock2(1'b0), .user_irq(user_irq)
    );

    always #50 clk = ~clk;              // 10 MHz

    reg [31:0] embd [0:63];
    reg [31:0] krope [0:63], vproj [0:63];
    reg [31:0] nwa [0:31], nwf [0:31];
    reg [31:0] rcos [0:15], rsin [0:15];
    reg [255:0] wq [0:223];
    reg [15:0]  wd [0:223];
    reg [31:0] tab [0:31];
    reg [31:0] status, got, data;
    reg [63:0] beat;
    reg [1:0]  flags;
    reg [1023:0] of_;
    integer i, b, p, guard, rows_done, f;

    task wb_write(input [31:0] addr, input [31:0] val);
        integer g;
        begin
            @(negedge clk);
            wbs_cyc = 1; wbs_stb = 1; wbs_we = 1; wbs_sel = 4'hF;
            wbs_adr = addr; wbs_dat = val;
            g = 0;
            while (!wbs_ack && g < 100000) begin @(negedge clk); g = g + 1; end
            if (g >= 100000) begin
                $display("FAIL wb_write timeout addr=%h", addr);
                $finish;
            end
            wbs_cyc = 0; wbs_stb = 0; wbs_we = 0;
            @(negedge clk);
        end
    endtask

    task wb_read(input [31:0] addr, output [31:0] val);
        integer g;
        begin
            @(negedge clk);
            wbs_cyc = 1; wbs_stb = 1; wbs_we = 0; wbs_sel = 4'h0;
            wbs_adr = addr;
            g = 0;
            while (!wbs_ack && g < 100000) begin @(negedge clk); g = g + 1; end
            if (g >= 100000) begin
                $display("FAIL wb_read timeout addr=%h", addr);
                $finish;
            end
            val = wbs_dat_o;
            wbs_cyc = 0; wbs_stb = 0;
            @(negedge clk);
        end
    endtask

    initial begin
        if (!$value$plusargs("o=%s", of_)) of_ = "L0.out_shuttle.hex";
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

        for (i = 0; i < 32; i = i + 1)
            wb_write(X_BASE + (i << 2), embd[32 + i]);
        for (i = 0; i < 32; i = i + 1) begin
            wb_write(K_BASE + (i << 2), krope[i]);
            wb_write(V_BASE + (i << 2), vproj[i]);
        end
        for (i = 0; i < 32; i = i + 1) begin
            wb_write(NW0_BASE + (i << 2), nwa[i]);
            wb_write(NW1_BASE + (i << 2), nwf[i]);
        end
        for (i = 0; i < 8; i = i + 1) begin
            tab[i] = rcos[8 + i];  tab[8 + i] = rcos[8 + i];
            tab[16 + i] = rsin[8 + i]; tab[24 + i] = rsin[8 + i];
        end
        for (i = 0; i < 32; i = i + 1)
            wb_write(RP_BASE + (i << 2), tab[i]);
        wb_write(SC_ADDR, 32'h3e800000);     // 0.25 = 1/sqrt(16)
        wb_write(CTRL, 32'h1);               // start

        rows_done = 0;
        guard = 0;
        status = 0;
        while (!status[0] && guard < 200000) begin
            guard = guard + 1;
            wb_read(STATUS, status);
            if (status[1] && status[17:13] == rows_done[4:0]) begin
                p = status[12:9] - 1;        // 0 q, 1 k, 2 v, 3 o, 4 gate, 5 up, 6 down
                for (b = 0; b < 5; b = b + 1) begin
                    if (b == 0) begin
                        beat = {48'd0, wd[p*32 + status[17:13]]};
                        flags = 2'b01;       // w_scale
                    end else begin
                        beat = wq[p*32 + status[17:13]][64*(b-1) +: 64];
                        flags = (b == 4) ? 2'b10 : 2'b00;   // w_last on the fourth weight beat
                    end
                    wb_write(WLO, beat[31:0]);
                    wb_write(WHI, beat[63:32]);
                    wb_write(WTRIG, {30'd0, flags});
                end
                rows_done = rows_done + 1;
                if (rows_done == 32) rows_done = 0;
            end
        end

        if (!status[0]) begin
            $display("FAIL no done after %0d polls", guard);
            $finish;
        end
        if (io_out[3] !== 1'b1 || user_irq[0] !== 1'b1 || la_data_out !== 128'd0) begin
            $display("FAIL status pins io_out[3]=%b user_irq=%b la_data_out=%h", io_out[3], user_irq, la_data_out);
            $finish;
        end
        if (io_oeb[7:0] !== 8'h00 || io_oeb[37:8] !== 30'h3FFFFFFF) begin
            $display("FAIL io_oeb=%h", io_oeb);
            $finish;
        end

        f = $fopen(of_, "w");
        for (i = 0; i < 32; i = i + 1) begin
            wb_read(RES_BASE + (i << 2), got);
            $fdisplay(f, "%08x", got);
        end
        $fclose(f);
        $display("PASS user_project_wrapper wrote 32 outputs in %0d polls", guard);
        $finish;
    end
endmodule
