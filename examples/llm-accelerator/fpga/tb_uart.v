// Streams one row of mini32's layer-0 attn_q weights over the UART and checks the row's result appears
// on y/done as bf6766e2, the reference value for L0.q_proj row 0. CLKS_PER_BIT is small here so the
// simulation is quick; the top's default is 115200 baud at 50 MHz.
`timescale 1ns/1ps
module tb_uart;
    localparam integer CPB = 8;

    reg clk = 0, rst = 1, rxd = 1;
    wire [31:0] y;
    wire done;

    uart_top #(.CLKS_PER_BIT(CPB)) dut (
        .clk(clk), .rst(rst), .rxd(rxd), .y(y), .done(done));

    always #5 clk = ~clk;

    integer i;

    task send_byte(input [7:0] v);
        begin
            rxd = 0;                                  // start bit
            repeat (CPB) @(negedge clk);
            for (i = 0; i < 8; i = i + 1) begin
                rxd = v[i];                           // LSB first
                repeat (CPB) @(negedge clk);
            end
            rxd = 1;                                  // stop bit
            repeat (CPB) @(negedge clk);
        end
    endtask

    task send_frame(input [7:0] flags, input [63:0] data);
        integer j;
        begin
            send_byte(flags);
            for (j = 0; j < 8; j = j + 1)
                send_byte(data[8*j +: 8]);
        end
    endtask

    initial begin
        @(negedge clk); #1; rst = 0;
        repeat (200) @(negedge clk);                  // bring-up writes the activation vector

        send_byte(8'hAA);                             // begin a row
        send_frame(8'h01, 64'h0000_0000_0000_1ec7);   // the block's fp16 scale
        send_frame(8'h00, 64'h09eb_092c_3c23_072d);
        send_frame(8'h00, 64'he7c7_bec4_dfed_017f);
        send_frame(8'h00, 64'h1336_1dce_b2e7_22d9);
        send_frame(8'h02, 64'h071b_e82e_25f7_1bf3);   // w_last

        repeat (50) @(negedge clk);
        if (!done || y !== 32'hbf6766e2) begin
            $display("FAIL done=%b y=%08x, want bf6766e2", done, y);
            $finish;
        end
        $display("PASS y = %08x over UART", y);
        $finish;
    end
endmodule
