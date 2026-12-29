// INT8 fully-connected layer, fully parallel (combinational).
//
//     y[j] = requant_int8( b[j] + sum_i x[i] * W[j][i] , SHIFT )
//
// - x, W: int8      - b, accumulator: int32      - y: int8
// - OUT x IN multipliers: one output vector per clock if registered outside.
//   Best for small layers; see int8_fc_seq.sv for the resource-saving version.
// - Weights/biases are ROMs initialised from hex files produced by
//   reference/gen_vectors.py (Vivado and Quartus infer ROMs from $readmemh).
// - Vectors are flattened into packed buses (element i = bits [8*i +: 8]) for
//   portability across simulators and synthesis tools.
module int8_fc #(
    parameter int IN     = 16,
    parameter int OUT    = 8,
    parameter int SHIFT  = 8,
    parameter     W_FILE = "vectors/fc_weights.hex",  // OUT*IN int8, row-major W[j][i]
    parameter     B_FILE = "vectors/fc_bias.hex"      // OUT int32
    // 0: weights/biases are ROMs from W_FILE/B_FILE (used by the testbenches).
    // 1: weights/biases come from the w_flat/b_flat ports, i.e. a register file loaded
    //    at run time. Synthesis uses 1, otherwise the tool folds the constant weights
    //    into the multipliers and the area numbers would not describe a real accelerator.
    ,parameter bit W_FROM_PORT = 1'b0
) (
    input  logic [IN*8-1:0]  x_flat,
    output logic [OUT*8-1:0] y_flat,
    input  logic [OUT*IN*8-1:0] w_flat,   // used only when W_FROM_PORT = 1
    input  logic [OUT*32-1:0]   b_flat
);
    import fxp_pkg::*;

    logic signed [7:0]  w_rom[OUT*IN];
    logic signed [31:0] b_rom[OUT];
    generate if (!W_FROM_PORT) begin : g_rom
        initial begin
            $readmemh(W_FILE, w_rom);
            $readmemh(B_FILE, b_rom);
        end
    end endgenerate

    // Results are built in a local variable and written to y_flat once, so that the block
    // never reads what it writes (Icarus Verilog puts whole vectors in always_comb lists).
    always @* begin : comb_fc
        logic signed [31:0] acc;
        logic [OUT*8-1:0] y;
        y = '0;
        for (int j = 0; j < OUT; j++) begin
            acc = W_FROM_PORT ? $signed(b_flat[32*j +: 32]) : b_rom[j];
            for (int i = 0; i < IN; i++)
                acc = acc + $signed(x_flat[8*i +: 8]) * (W_FROM_PORT ? $signed(w_flat[8*(j*IN + i) +: 8]) : w_rom[j*IN + i]);
            y[8*j +: 8] = requant_int8(acc, SHIFT);
        end
        y_flat = y;
    end
endmodule
