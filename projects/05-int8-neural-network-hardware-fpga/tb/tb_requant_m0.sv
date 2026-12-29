// Bit-exact check of fxp_pkg::requant_int8_m0 against reference/int8_ref.py (2,000 cases,
// including int32 extremes and multipliers from 2^-24 to almost 1).
`include "config.svh"
`timescale 1ns/1ps
module tb_requant_m0;
    import fxp_pkg::*;
    localparam int N = `N_REQ;
    logic [31:0] acc_mem[N], m0_mem[N];
    logic [7:0]  n_mem[N], y_exp[N];
    logic signed [7:0] y;
    int errors = 0;
    initial begin
        $readmemh("vectors/req_acc.hex", acc_mem);
        $readmemh("vectors/req_m0.hex", m0_mem);
        $readmemh("vectors/req_n.hex", n_mem);
        $readmemh("vectors/req_y.hex", y_exp);
        for (int t = 0; t < N; t++) begin
            y = requant_int8_m0($signed(acc_mem[t]), $signed(m0_mem[t]), int'(n_mem[t]));
            if (y !== $signed(y_exp[t])) begin
                if (errors < 10) $display("MISMATCH %0d: acc=%0d m0=%0d n=%0d got %0d expected %0d",
                                          t, $signed(acc_mem[t]), m0_mem[t], n_mem[t], y, $signed(y_exp[t]));
                errors++;
            end
        end
        if (errors == 0) $display("PASS tb_requant_m0: %0d cases bit-exact", N);
        else $display("FAIL tb_requant_m0: %0d mismatches", errors);
        $finish;
    end
endmodule
