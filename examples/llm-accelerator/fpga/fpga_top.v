// FPGA bring-up wrapper for llm_accel: one Q8_0 row of weights and one Q8_0 activation vector live in
// constant ROMs (case statements, no $readmemh, so they synthesise in Vivado and Yosys alike), and a
// `go` pulse runs the whole protocol the ASIC top expects: load the activation vector, pulse start,
// stream the five weight beats, wait for y_valid and latch the result.
//
// The data is row 0 of layer 0's q_proj of the mini32 model (work/llm-accel/vectors):
//   weights: blk.0.attn_q.weight.qs.hex line 1, scale blk.0.attn_q.weight.d.hex line 1 (1ec7)
//   activations: L0.attn_norm.q8.qs.hex line 1, scale L0.attn_norm.q8.d.hex line 1 (24fb)
// so y should read 32'hbf6766e2 (L0.q_proj.hex line 1) when the engine is driven correctly.
//
// Handshake: raise `go` for one clock, `busy` goes high, `done` rises with the result on `y` and stays
// high until the next `go`.
module fpga_top (
    input  wire        clk,
    input  wire        rst,          // active high, synchronous
    input  wire        go,           // one-cycle request
    output reg  [31:0] y,            // float32 result of the last run
    output reg         done,         // set when `y` holds the result, cleared by `go`
    output wire        busy          // engine is streaming / accumulating
);

    // ---------------------------------------------------------------- constant ROMs
    // One Q8_0 block per ROM: element j at bits [8j+7:8j]. The block is a 256-bit word in the hex files
    // (byte 0 is element 0), so it is split into four 64-bit words, word w holding elements 8w..8w+7
    // little-endian. Each function is a case statement over that word index. Only block 0 is non-zero:
    // the rest of the vector is written as zeros.
    function automatic [63:0] w_rom(input [1:0] word);
        case (word)
            2'd0: w_rom = 64'h09eb092c3c23072d;   // elements  0.. 7
            2'd1: w_rom = 64'he7c7bec4dfed017f;   // elements  8..15
            2'd2: w_rom = 64'h13361dceb2e722d9;   // elements 16..23
            2'd3: w_rom = 64'h071be82e25f71bf3;   // elements 24..31
        endcase
    endfunction

    function automatic [63:0] a_rom(input [1:0] word);
        case (word)
            2'd0: a_rom = 64'hcb7fcb2317fc08f8;   // elements  0.. 7
            2'd1: a_rom = 64'h1845f61ef1004325;   // elements  8..15
            2'd2: a_rom = 64'hbcb6f131bb41ecb9;   // elements 16..23
            2'd3: a_rom = 64'he8a6d9ebc8c520f3;   // elements 24..31
        endcase
    endfunction

    // ---------------------------------------------------------------- engine
    reg         start, w_valid, w_scale, w_last;
    reg  [63:0] w_data;
    reg         a_we, s_we;
    reg         r_we;
    reg  [4:0]  r_addr;
    reg  [31:0] r_wdata;
    reg  [4:0]  a_addr;
    reg  [63:0] a_data;
    reg  [2:0]  s_addr;
    reg  [15:0] s_data;
    wire        y_valid;
    wire        w_ready;
    wire [31:0] y_engine;

    llm_accel u_accel (
        .clk(clk), .rst(rst), .start(start),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .a_we(a_we), .a_addr(a_addr), .a_data(a_data),
        .s_we(s_we), .s_addr(s_addr), .s_data(s_data),
        .r_we(r_we), .r_addr(r_addr), .r_wdata(r_wdata), .r_sel(5'd0),
        .w_ready(w_ready), .y_valid(y_valid), .y(y_engine)
    );

    // ---------------------------------------------------------------- sequencer
    // step counts 0..19 activation words, 20..24 block scales, 25..29 weight beats (0..4 within block 0);
    // `word` counts the 64-bit word inside the block (0..3). The ROM word is read combinationally from
    // `word` and registered into a_data / w_data on the same edge that `word` advances.
    localparam [2:0] S_IDLE = 3'd0, S_LOAD = 3'd1, S_RZERO = 3'd5, S_START = 3'd2, S_STREAM = 3'd3, S_WAIT = 3'd4;
    reg [2:0] state;
    reg [5:0] step;
    reg [1:0] word;
    reg [4:0] frame;                               // cycles since the weight stream started

    wire [4:0] beat = step - 5'd25;
    wire [4:0] next = step + 5'd1;

    always @(posedge clk) begin
        if (rst) begin
            state   <= S_IDLE;
            step    <= 5'd0;
            word    <= 2'd0;
            frame   <= 5'd0;
            start   <= 1'b0;
            w_valid <= 1'b0;
            w_scale <= 1'b0;
            w_last  <= 1'b0;
            w_data  <= 64'd0;
            a_we    <= 1'b0;
            a_addr  <= 5'd0;
            a_data  <= 64'd0;
            s_we    <= 1'b0;
            s_addr  <= 3'd0;
            s_data  <= 16'd0;
            y       <= 32'd0;
            done    <= 1'b0;
        end else begin
            start   <= 1'b0;
            w_valid <= 1'b0;
            a_we    <= 1'b0;
            s_we    <= 1'b0;
            r_we    <= 1'b0;
            r_wdata <= 32'd0;

            case (state)
                S_IDLE: begin
                    if (go) begin
                        done  <= 1'b0;
                        step  <= 5'd0;
                        word  <= 2'd0;
                        frame <= 5'd0;
                        state <= S_LOAD;
                    end
                end

                // 20 words of 8 int8 activations (block k, elements 8w..8w+7 at word 4k+w); only block 0
                // is non-zero here, the rest are written as zeros so the whole vector is defined
                S_LOAD: begin
                    if (step < 5'd20) begin
                        a_we   <= 1'b1;
                        a_addr <= step;
                        a_data <= (step < 5'd4) ? a_rom(word) : 64'd0;
                        word   <= word + 2'd1;                    // wraps 3 -> 0 at the next block
                        step   <= next;
                    end else if (step < 5'd25) begin
                        s_we   <= 1'b1;
                        s_addr <= step - 5'd20;                   // 20 -> 0, ..., 24 -> 4
                        s_data <= (step == 5'd20) ? 16'h24fb : 16'h0000;
                        step   <= next;
                    end else begin
                        word  <= 2'd0;
                        step  <= 6'd0;
                        state <= S_RZERO;
                    end
                end

                // a plain matvec: 32 zeros in the residual buffer
                S_RZERO: begin
                    if (step < 6'd32) begin
                        r_we    <= 1'b1;
                        r_addr  <= step[4:0];
                        r_wdata <= 32'd0;
                        step    <= step + 6'd1;
                    end else begin
                        r_we  <= 1'b0;
                        state <= S_START;
                    end
                end

                // one start pulse, then the five weight beats
                S_START: begin
                    frame <= 5'd1;
                    start <= 1'b1;
                    step  <= 6'd25;
                    state <= S_STREAM;
                end

                // beat 0 carries the block's fp16 scale in [15:0], beats 1..4 its eight int8 weights
                S_STREAM: begin
                    frame   <= frame + 5'd1;
                    w_valid <= 1'b1;
                    w_scale <= (beat == 5'd0);
                    w_last  <= (beat == 5'd4);
                    w_data  <= (beat == 5'd0) ? {48'd0, 16'h1ec7} : w_rom(word);
                    if (beat == 5'd4) begin
                        step  <= 5'd0;
                        state <= S_WAIT;      // the beat goes out on this edge, step is unused there
                    end else begin
                        word <= (beat == 5'd0) ? 2'd0 : word + 2'd1;
                        step <= next;
                    end
                end

                // y_valid is a one-cycle pulse and llm_accel does not export the engine's busy, so the
                // wait also counts cycles from start: the row takes 27 cycles and y_valid comes no
                // earlier than frame 7, so a stale y_valid from an earlier run cannot complete it.
                S_WAIT: begin
                    frame <= frame + 5'd1;
                    if (y_valid && frame >= 5'd5) begin
                        y     <= y_engine;
                        done  <= 1'b1;
                        state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    assign busy = (state != S_IDLE);

endmodule
