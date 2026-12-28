// Synthesis wrappers for the binary cores: inputs registered so the tools see a
// register-to-register path (the dot core's accumulator and outputs are already registered).
module syn_bnn_dot #(parameter integer WORD_W = 32) (
    input  wire clk, rst_n, start, word_valid, last_word,
    input  wire [WORD_W-1:0] a_in, w_in,
    output wire done,
    output wire signed [31:0] acc_out
);
    reg [WORD_W-1:0] a_r, w_r; reg s_r, v_r, l_r;
    always @(posedge clk) begin a_r <= a_in; w_r <= w_in; s_r <= start; v_r <= word_valid; l_r <= last_word; end
    xnor_popcount_dot #(.N_BITS(256), .WORD_W(WORD_W)) u_dot (
        .clk(clk), .rst_n(rst_n), .start(s_r), .a_word(a_r), .w_word(w_r),
        .word_valid(v_r), .last_word(l_r), .done(done), .acc_out(acc_out));
endmodule

module syn_bnn_dot32  (input wire clk, rst_n, start, word_valid, last_word, input wire [31:0]  a_in, w_in, output wire done, output wire signed [31:0] acc_out);
    syn_bnn_dot #(.WORD_W(32))  u (.*);
endmodule
module syn_bnn_dot64  (input wire clk, rst_n, start, word_valid, last_word, input wire [63:0]  a_in, w_in, output wire done, output wire signed [31:0] acc_out);
    syn_bnn_dot #(.WORD_W(64))  u (.*);
endmodule
module syn_bnn_dot128 (input wire clk, rst_n, start, word_valid, last_word, input wire [127:0] a_in, w_in, output wire done, output wire signed [31:0] acc_out);
    syn_bnn_dot #(.WORD_W(128)) u (.*);
endmodule

// 16-neuron binary layer, 32-bit words, sign activation
module syn_bnn_layer16 (
    input  wire clk, rst_n, start, word_valid, last_word,
    input  wire [31:0]      a_in,
    input  wire [16*32-1:0] w_in,
    input  wire [16*32-1:0] thresh_in,
    output wire done,
    output wire [15:0] out_bits
);
    reg [31:0] a_r; reg [16*32-1:0] w_r, t_r; reg s_r, v_r, l_r;
    always @(posedge clk) begin a_r <= a_in; w_r <= w_in; t_r <= thresh_in; s_r <= start; v_r <= word_valid; l_r <= last_word; end
    wire [16*32-1:0] dots;
    bnn_layer #(.N_BITS(256), .WORD_W(32), .N_NEURONS(16)) u_layer (
        .clk(clk), .rst_n(rst_n), .start(s_r), .a_word(a_r), .w_words(w_r), .thresh(t_r),
        .word_valid(v_r), .last_word(l_r), .done(done), .out_bits(out_bits), .dots(dots));
endmodule
