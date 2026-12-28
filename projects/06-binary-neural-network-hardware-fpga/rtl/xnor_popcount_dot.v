module xnor_popcount_dot #(
    parameter integer N_BITS   = 256,  // total vector length
    parameter integer WORD_W   = 32,    // packing width
    parameter integer N_WORDS  = N_BITS / WORD_W
)(
    input  wire                 clk,
    input  wire                 rst_n,

    input  wire                 start,
    input  wire [WORD_W-1:0]    a_word,
    input  wire [WORD_W-1:0]    w_word,
    input  wire                 word_valid,
    input  wire                 last_word,

    output reg                  done,
    output reg signed [31:0]    acc_out
);
    wire [WORD_W-1:0] xnor_bits = ~(a_word ^ w_word);

    // WORD_W can be any multiple of 32: one 32-bit popcount tree per 32 bits, then a sum.
    localparam integer N_PC = WORD_W / 32;
    wire [5:0] pc_part [0:N_PC-1];
    genvar g;
    generate
        for (g = 0; g < N_PC; g = g + 1) begin : GEN_PC
            popcount32 u_pc (.x(xnor_bits[32*g +: 32]), .count(pc_part[g]));
        end
    endgenerate
    integer k;
    reg [15:0] pc;
    always @* begin
        pc = 16'd0;
        for (k = 0; k < N_PC; k = k + 1) pc = pc + pc_part[k];
    end

    // signed contribution of this word: 2*popcount - WORD_W
    wire signed [31:0] contrib = $signed({16'd0, pc}) * 2 - WORD_W;

    reg signed [31:0] acc;

    always @(posedge clk) begin
        if (!rst_n) begin
            acc     <= 0;
            done    <= 0;
            acc_out <= 0;
        end else begin
            done <= 0;

            // `start` clears the accumulator. If the first word arrives in the
            // same cycle, it must be added to 0, not to the previous result.
            if (word_valid) begin
                acc <= (start ? 32'sd0 : acc) + contrib;
                if (last_word) begin
                    acc_out <= (start ? 32'sd0 : acc) + contrib;
                    done    <= 1'b1;
                end
            end else if (start) begin
                acc <= 0;
            end
        end
    end

endmodule
