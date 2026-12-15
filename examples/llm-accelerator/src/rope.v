// RoPE ("norm" mode) for the model's shape: 32 values = 2 heads of 16, the first 16 dims rotated in
// pairs, matching hwmath.rope:
//
//   y[2i]   = x[2i] * cos[i] - x[2i+1] * sin[i]
//   y[2i+1] = x[2i] * sin[i] + x[2i+1] * cos[i]
//
// Both heads share one cos/sin table of 8 pairs. The table is loaded per position over its own port:
// words 0..15 are cos (head 0 then head 1, duplicated by the caller), 16..31 are sin. Six float
// operations per pair, one per cycle, and the two results are written as they are ready: 96 cycles.
module rope (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire        x_we,
    input  wire [4:0]  x_addr,
    input  wire [31:0] x_data,
    input  wire        t_we,
    input  wire [4:0]  t_addr,
    input  wire [31:0] t_data,
    output reg         y_we,
    output reg  [4:0]  y_addr,
    output reg  [31:0] y_data,
    output reg         done
);
    localparam [2:0] IDLE = 3'd0, OP1 = 3'd1, OP2 = 3'd2, OUT0 = 3'd3,
                     OP3 = 3'd4, OP4 = 3'd5, OUT1 = 3'd6, DONE = 3'd7;

    reg [31:0] x [0:31];
    reg [31:0] tab [0:31];
    reg [31:0] p1, p2, p3, p4;
    reg [4:0]  i;                       // pair 0..15: head i[3], pair index i[2:0]
    reg [2:0]  st;

    always @(posedge clk) begin
        if (x_we) x[x_addr] <= x_data;
        if (t_we) tab[t_addr] <= t_data;
    end

    wire [4:0] base = {i[3], i[2:0], 1'b0};         // head*16 + 2*k
    wire [4:0] ta   = {1'b0, i[3], i[2:0]};         // head*8 + k
    wire [31:0] xa = x[base];
    wire [31:0] xb = x[base + 5'd1];
    wire [31:0] cc = tab[ta];
    wire [31:0] ss = tab[5'd16 + ta];

    reg [31:0] opa, opb;
    reg        is_mul;
    always @* begin
        opa = 32'd0;
        opb = 32'd0;
        is_mul = 1'b0;
        case (st)
            OP1:  begin is_mul = 1'b1; opa = xa; opb = cc; end   // x0*c
            OP2:  begin is_mul = 1'b1; opa = xb; opb = ss; end   // x1*s
            OUT0: begin opa = p1; opb = {~p2[31], p2[30:0]}; end // - x1*s
            OP3:  begin is_mul = 1'b1; opa = xa; opb = ss; end   // x0*s
            OP4:  begin is_mul = 1'b1; opa = xb; opb = cc; end   // x1*c
            OUT1: begin opa = p3; opb = p4; end                  // +
            default: ;
        endcase
    end

    wire [31:0] mul, add;
    fp_mul_core u_mul (.a(opa), .b(opb), .y(mul));
    fp_add_core u_add (.a(opa), .b(opb), .y(add));

    always @(posedge clk) begin
        y_we <= 1'b0;
        done <= 1'b0;
        if (rst) begin
            st <= IDLE;
            i  <= 5'd0;
        end else begin
            case (st)
                IDLE: if (start) begin
                    i  <= 5'd0;
                    st <= OP1;
                end
                OP1: begin p1 <= mul; st <= OP2; end
                OP2: begin p2 <= mul; st <= OUT0; end
                OUT0: begin
                    y_we   <= 1'b1;
                    y_addr <= base;
                    y_data <= add;
                    st     <= OP3;
                end
                OP3: begin p3 <= mul; st <= OP4; end
                OP4: begin p4 <= mul; st <= OUT1; end
                OUT1: begin
                    y_we   <= 1'b1;
                    y_addr <= base + 5'd1;
                    y_data <= add;
                    i      <= i + 5'd1;
                    st     <= (i == 5'd15) ? DONE : OP1;
                end
                DONE: begin
                    done <= 1'b1;
                    st   <= IDLE;
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
