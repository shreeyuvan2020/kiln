module accum8 (
    input  wire        sysclk,
    input  wire        rst,
    input  wire [7:0]  din,
    output reg  [15:0] total
);
    always @(posedge sysclk) begin
        if (rst) total <= 16'd0;
        else     total <= total + din;
    end
endmodule
