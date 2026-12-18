// Loads a vector over the UART, streams one row of mini32's layer-0 attn_q weights, and checks the
// result comes back as bf6766e2, the reference value for L0.q_proj row 0. CLKS_PER_BIT is small so the
// simulation is quick; the top's default is 115200 baud at 50 MHz.
`timescale 1ns/1ps
module tb_uart;
    localparam integer CPB = 8;

    reg clk = 0, rst = 1, rxd = 1;
    wire txd;
    wire [31:0] y;
    wire done;

`ifdef ICEPI
    wire txd_i;
    wire led0, led1, led2, led3, led4;
    icepi_top #(.CLKS_PER_BIT(CPB)) dut (
        .clk(clk), .btn_n(~rst), .usb_rx(rxd), .usb_tx(txd_i),
        .led0(led0), .led1(led1), .led2(led2), .led3(led3), .led4(led4));
    assign txd = txd_i;
    assign y = dut.y;
    assign done = dut.done;
`else
    uart_top #(.CLKS_PER_BIT(CPB)) dut (
        .clk(clk), .rst(rst), .rxd(rxd), .txd(txd), .y(y), .done(done));
`endif

    // decode txd with a real receiver, fed from a negedge copy so the two never race on one clock
    reg txd_n = 1;
    always @(negedge clk) txd_n <= txd;
    wire [7:0] rdata;
    wire       rvalid;
    uart_rx #(.CLKS_PER_BIT(CPB)) u_mon (
        .clk(clk), .rst(rst), .rxd(txd_n), .data(rdata), .valid(rvalid));

    always #5 clk = ~clk;

    integer i;
    reg [63:0] act [0:19];
    reg [15:0] scl [0:4];

    task send_byte(input [7:0] v);
        integer bi;                        // task-local: sharing the caller's loop variable would
        begin                              // clobber its counter and run the frame loops wild
            rxd = 0;
            repeat (CPB) @(negedge clk);
            for (bi = 0; bi < 8; bi = bi + 1) begin
                rxd = v[bi];
                repeat (CPB) @(negedge clk);
            end
            rxd = 1;
            repeat (CPB) @(negedge clk);
        end
    endtask

    task send_cmd(input [7:0] c, input [7:0] a0, input [7:0] a1, input [7:0] a2, input [63:0] d);
        integer bj;
        begin
            send_byte(c);
            send_byte(a0);
            send_byte(a1);
            send_byte(a2);
            for (bj = 0; bj < 8; bj = bj + 1)
                send_byte(d[8*bj +: 8]);
        end
    endtask

    task recv_byte(output [7:0] v);
        integer g;
        begin
            g = 0;
            while (!rvalid) begin
                @(negedge clk);
                g = g + 1;
                if (g > 40000) begin
                    $display("FAIL no result byte, done=%b y=%08x", done, y);
                    $finish;
                end
            end
            v = rdata;
            @(negedge clk);
        end
    endtask

    reg [7:0] b;
    reg [31:0] got;

    initial begin
        act[0] = 64'hcb7f_cb23_17fc_08f8;      // block 0 of L0.attn_norm.q8
        act[1] = 64'h1845_f61e_f100_4325;
        act[2] = 64'hbcb6_f131_bb41_ecb9;
        act[3] = 64'he8a6_d9eb_c8c5_20f3;
        for (i = 4; i < 20; i = i + 1) act[i] = 64'd0;
        scl[0] = 16'h24fb;                      // its fp16 scale
        for (i = 1; i < 5; i = i + 1) scl[i] = 16'd0;

        @(negedge clk); #1; rst = 0;
        repeat (20) @(negedge clk);

        for (i = 0; i < 20; i = i + 1) send_cmd(8'h02, i[7:0], 8'd0, 8'd0, act[i]);
        for (i = 0; i < 5; i = i + 1)  send_cmd(8'h03, i[7:0], 8'd0, 8'd0, {48'd0, scl[i]});
        for (i = 0; i < 32; i = i + 1) send_cmd(8'h05, i[7:0], 8'd0, 8'd0, 64'd0);

        send_cmd(8'h04, 8'd0, 8'd0, 8'd0, 64'd0);                      // start
        send_cmd(8'h01, 8'h01, 8'd0, 8'd0, 64'h0000_0000_0000_1ec7);   // scale beat
        send_cmd(8'h01, 8'h00, 8'd0, 8'd0, 64'h09eb_092c_3c23_072d);
        send_cmd(8'h01, 8'h00, 8'd0, 8'd0, 64'he7c7_bec4_dfed_017f);
        send_cmd(8'h01, 8'h00, 8'd0, 8'd0, 64'h1336_1dce_b2e7_22d9);
        send_cmd(8'h01, 8'h02, 8'd0, 8'd0, 64'h071b_e82e_25f7_1bf3);   // w_last

        recv_byte(b);
        if (b != 8'hCC) begin
            $display("FAIL header %02x", b);
            $finish;
        end
        got = 32'd0;
        for (i = 0; i < 4; i = i + 1) begin
            recv_byte(b);
            got = got | ({24'd0, b} << (8 * i));
        end
        if (got !== 32'hbf6766e2) begin
            $display("FAIL y = %08x, want bf6766e2", got);
            $finish;
        end
`ifdef ICEPI
        if ({led4, led3, led2, led1, led0} !== {got[3:0], 1'b1}) begin
            $display("FAIL leds = %b%b%b%b%b, want %b (done=1, y[3:0]=%x)", led4, led3, led2, led1, led0, {got[3:0], 1'b1}, got[3:0]);
            $finish;
        end
`endif
        $display("PASS y = %08x over UART", got);
        $finish;
    end
endmodule
