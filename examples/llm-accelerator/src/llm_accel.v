// The accelerator chip: the Q8_0 matrix-vector engine of qmv.v plus the activation vector it works
// against, on chip. Weights stream in over w_*, one row per start; the activation vector (up to five
// Q8_0 blocks of 32 int8) and its fp16 block scales are written once per token position through the
// a_* and s_* ports.
//
// What is on chip: the integer block dot products, the fp16 scale multiply, the exact 64-bit
// accumulation and the single float32 rounding, i.e. everything a llama projection does with its
// weights and activations. What is not: RMSNorm, RoPE, attention, softmax, SwiGLU and the embedding
// table stay on the host, and the weights are not stored on chip (streaming them is what keeps the die
// small and lets the flow run Magic DRC and Netgen LVS, which SRAM macros would disable).
module llm_accel (
    input  wire        clk,
    input  wire        rst,
    // weight stream: 5 beats per 32-weight block, the first with w_scale set (fp16 scale in [15:0])
    input  wire        start,
    input  wire        w_valid,
    input  wire        w_scale,
    input  wire        w_last,
    input  wire [63:0] w_data,
    // activation vector: 20 words of 8 int8 (block k, elements 8w..8w+7 at word 4k+w)
    input  wire        a_we,
    input  wire [4:0]  a_addr,
    input  wire [63:0] a_data,
    // activation block scales: 5 fp16, one per block
    input  wire        s_we,
    input  wire [2:0]  s_addr,
    input  wire [15:0] s_data,
    // residual vector: 32 float32, one added to each row's result (write +0 for a plain matvec)
    input  wire        r_we,
    input  wire [4:0]  r_addr,
    input  wire [31:0] r_wdata,
    input  wire [4:0]  r_sel,
    output wire        w_ready,
    output wire        y_valid,
    output wire [31:0] y
);
    reg [1279:0] aq;
    reg [79:0]   ad;
    reg [31:0]   res [0:31];
    reg [4:0]    r_sel_r;                 // the residual element this row adds, held from start

    always @(posedge clk) begin
        if (a_we) aq[{a_addr, 6'b000000} +: 64] <= a_data;   // a_addr counts 64-bit words
        if (s_we) ad[{s_addr, 4'b0000} +: 16] <= s_data;     // s_addr counts 16-bit scales
        if (r_we) res[r_addr] <= r_wdata;
        if (start) r_sel_r <= r_sel;
    end

    qmv u_qmv (
        .clk(clk), .rst(rst), .start(start),
        .w_valid(w_valid), .w_scale(w_scale), .w_last(w_last), .w_data(w_data),
        .aq(aq), .ad(ad), .r_sel(r_sel), .r_data(res[r_sel_r]),
        .w_ready(w_ready), .busy(), .y_valid(y_valid), .y(y)
    );
endmodule
