// Binary fully-connected layer with sign activation.
//
// N_NEURONS neurons share the same binary input vector, streamed WORD_W bits per cycle.
// Each neuron gets its own weight word every cycle (w_words, one WORD_W slice per neuron),
// computes dot = 2*popcount(XNOR(a, w)) - N_BITS, and outputs one bit:
//
//     out_bit[j] = (dot[j] >= thresh[j])      1 -> +1, 0 -> -1
//
// The threshold folds batch normalisation and the sign function into one comparison, which
// is how binary networks are deployed. out_bits is packed exactly like an input word, so it
// can feed the next binary layer directly.
module bnn_layer #(
    parameter integer N_BITS    = 256,
    parameter integer WORD_W    = 32,
    parameter integer N_NEURONS = 16
)(
    input  wire                           clk,
    input  wire                           rst_n,
    input  wire                           start,
    input  wire [WORD_W-1:0]              a_word,
    input  wire [N_NEURONS*WORD_W-1:0]    w_words,
    input  wire [N_NEURONS*32-1:0]        thresh,     // signed, one per neuron
    input  wire                           word_valid,
    input  wire                           last_word,
    output reg                            done,
    output reg  [N_NEURONS-1:0]           out_bits,
    output wire [N_NEURONS*32-1:0]        dots         // signed dot products (for debug)
);
    wire [N_NEURONS-1:0] dot_done;
    genvar j;
    generate
        for (j = 0; j < N_NEURONS; j = j + 1) begin : GEN_NEURON
            xnor_popcount_dot #(.N_BITS(N_BITS), .WORD_W(WORD_W)) u_dot (
                .clk(clk), .rst_n(rst_n), .start(start),
                .a_word(a_word), .w_word(w_words[WORD_W*j +: WORD_W]),
                .word_valid(word_valid), .last_word(last_word),
                .done(dot_done[j]), .acc_out(dots[32*j +: 32]));
        end
    endgenerate

    // Sign activation, registered one cycle after the dot products are ready
    integer n;
    always @(posedge clk) begin
        if (!rst_n) begin
            done <= 1'b0;
            out_bits <= {N_NEURONS{1'b0}};
        end else begin
            done <= dot_done[0];
            if (dot_done[0])
                for (n = 0; n < N_NEURONS; n = n + 1)
                    out_bits[n] <= ($signed(dots[32*n +: 32]) >= $signed(thresh[32*n +: 32]));
        end
    end
endmodule
