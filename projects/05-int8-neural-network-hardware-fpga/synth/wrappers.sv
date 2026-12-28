// Synthesis wrappers: every input and output is registered, so (1) the tools see a
// realistic register-to-register path for Fmax, and (2) the weights live in a register
// file loaded at run time (W_FROM_PORT = 1), not in constant ROMs that synthesis would fold.

// 16 -> 8 fully-parallel FC: 128 multipliers, one vector per clock
module syn_fc_parallel (
    input  logic clk,
    input  logic [16*8-1:0]  x_in,
    input  logic [8*16*8-1:0] w_in,
    input  logic [8*32-1:0]  b_in,
    output logic [8*8-1:0]   y_out
);
    logic [16*8-1:0] x_r; logic [8*16*8-1:0] w_r; logic [8*32-1:0] b_r; logic [8*8-1:0] y;
    always_ff @(posedge clk) begin x_r <= x_in; w_r <= w_in; b_r <= b_in; y_out <= y; end
    int8_fc #(.IN(16), .OUT(8), .SHIFT(8), .W_FROM_PORT(1)) u_fc (
        .x_flat(x_r), .y_flat(y), .w_flat(w_r), .b_flat(b_r));
endmodule

// 16 -> 8 sequential FC: 8 multipliers, one vector every 17 clocks
module syn_fc_sequential (
    input  logic clk, rst, start,
    input  logic [16*8-1:0]  x_in,
    input  logic [8*16*8-1:0] w_in,
    input  logic [8*32-1:0]  b_in,
    output logic busy, done,
    output logic [8*8-1:0]   y_out
);
    logic [16*8-1:0] x_r; logic [8*16*8-1:0] w_r; logic [8*32-1:0] b_r;
    always_ff @(posedge clk) begin x_r <= x_in; w_r <= w_in; b_r <= b_in; end
    int8_fc_seq #(.IN(16), .OUT(8), .SHIFT(8), .W_FROM_PORT(1)) u_fc (
        .clk(clk), .rst(rst), .start(start), .x_flat(x_r), .busy(busy), .done(done),
        .y_flat(y_out), .w_flat(w_r), .b_flat(b_r));
endmodule

// One 32-element INT8 dot product per clock (for the comparison with the binary core)
module syn_int8_dot32 (
    input  logic clk,
    input  logic [32*8-1:0] x_in,
    input  logic [32*8-1:0] w_in,
    output logic [7:0]      y_out
);
    logic [32*8-1:0] x_r, w_r; logic [7:0] y;
    always_ff @(posedge clk) begin x_r <= x_in; w_r <= w_in; y_out <= y; end
    int8_fc #(.IN(32), .OUT(1), .SHIFT(8), .W_FROM_PORT(1)) u_dot (
        .x_flat(x_r), .y_flat(y), .w_flat(w_r), .b_flat(32'd0));
endmodule

// Requantization alone: power-of-two shift vs TFLite-style M0 multiplier
module syn_requant_shift (input logic clk, input logic [31:0] acc_in, output logic [7:0] y_out);
    import fxp_pkg::*;
    logic [31:0] acc_r;
    always_ff @(posedge clk) begin acc_r <= acc_in; y_out <= requant_int8(acc_r, 8); end
endmodule

module syn_requant_m0 (input logic clk, input logic [31:0] acc_in, m0_in, input logic [4:0] n_in,
                       output logic [7:0] y_out);
    import fxp_pkg::*;
    logic [31:0] acc_r, m0_r; logic [4:0] n_r;
    always_ff @(posedge clk) begin
        acc_r <= acc_in; m0_r <= m0_in; n_r <= n_in;
        y_out <= requant_int8_m0(acc_r, m0_r, n_r);
    end
endmodule
