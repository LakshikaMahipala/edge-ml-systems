// Binary layer: streams 100 random input vectors through 16 neurons and checks every
// dot product and every sign-activation output bit against reference/gen_vectors.py.
`include "config.svh"
`timescale 1ns/1ps
module tb_bnn_layer;
    localparam int N_BITS = `N_BITS, WORD_W = `WORD_W, N_WORDS = N_BITS / WORD_W;
    localparam int NN = `N_NEURONS, N = `N_LAYER_TESTS;

    logic clk = 0, rst_n = 0, start = 0, word_valid = 0, last_word = 0, done;
    logic [WORD_W-1:0] a_word = '0;
    logic [NN*WORD_W-1:0] w_words = '0;
    logic [NN*32-1:0] thresh;
    logic [NN-1:0] out_bits;
    logic [NN*32-1:0] dots;

    logic [WORD_W-1:0]    a_mem[N*N_WORDS];
    logic [NN*WORD_W-1:0] w_mem[N_WORDS];
    logic [31:0] th_mem[NN], dots_exp[N*NN];
    logic [15:0] bits_exp[N];
    int errors = 0;

    always #5 clk = ~clk;
    bnn_layer #(.N_BITS(N_BITS), .WORD_W(WORD_W), .N_NEURONS(NN)) dut (.*);

    initial begin
        $readmemh("vectors/layer_a.hex", a_mem);
        $readmemh("vectors/layer_w.hex", w_mem);
        $readmemh("vectors/layer_thresh.hex", th_mem);
        $readmemh("vectors/layer_dots.hex", dots_exp);
        $readmemh("vectors/layer_bits.hex", bits_exp);
        for (int j = 0; j < NN; j++) thresh[32*j +: 32] = th_mem[j];
        repeat (2) @(posedge clk);
        rst_n <= 1;
        for (int t = 0; t < N; t++) begin
            for (int k = 0; k < N_WORDS; k++) begin
                @(posedge clk);
                start <= (k == 0); word_valid <= 1; last_word <= (k == N_WORDS - 1);
                a_word <= a_mem[t*N_WORDS + k]; w_words <= w_mem[k];
            end
            @(posedge clk) begin start <= 0; word_valid <= 0; last_word <= 0; end
            @(posedge done); #1;
            for (int j = 0; j < NN; j++)
                if ($signed(dots[32*j +: 32]) !== $signed(dots_exp[t*NN + j])) errors++;
            if (out_bits !== bits_exp[t][NN-1:0]) begin
                if (errors < 10) $display("MISMATCH test %0d: bits %h expected %h", t, out_bits, bits_exp[t]);
                errors++;
            end
        end
        if (errors == 0) $display("PASS tb_bnn_layer: %0d vectors x %0d neurons (WORD_W=%0d), dots and sign bits", N, NN, WORD_W);
        else $display("FAIL tb_bnn_layer: %0d mismatches", errors);
        $finish;
    end
endmodule
