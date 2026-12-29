// Checks int8_fc_seq against reference vectors, and that latency is IN + 1 cycles.
`include "config.svh"
`timescale 1ns/1ps
module tb_int8_fc_seq;
    localparam int IN = `FC_IN, OUT = `FC_OUT, N = `N_TESTS;

    logic clk = 0, rst = 1, start = 0, busy, done;
    logic [IN*8-1:0]  x_flat;
    logic [OUT*8-1:0] y_flat;
    logic [7:0] x_mem[N*IN];
    logic [7:0] y_exp[N*OUT];
    int errors = 0, cycles;
    time t_start;

    always #5 clk = ~clk;

    int8_fc_seq #(.IN(IN), .OUT(OUT), .SHIFT(`FC_SHIFT)) dut (
        .clk(clk), .rst(rst), .start(start), .x_flat(x_flat),
        .busy(busy), .done(done), .y_flat(y_flat), .w_flat('0), .b_flat('0));

    // Second instance: same weights, but delivered through the run-time ports (W_FROM_PORT = 1)
    logic [7:0]  w_mem[OUT*IN];
    logic [31:0] b_mem[OUT];
    logic [OUT*IN*8-1:0] w_bus;
    logic [OUT*32-1:0]   b_bus;
    logic busy_p, done_p; logic [OUT*8-1:0] y_port;
    int port_mismatches = 0;
    int8_fc_seq #(.IN(IN), .OUT(OUT), .SHIFT(`FC_SHIFT), .W_FROM_PORT(1)) dut_port (
        .clk(clk), .rst(rst), .start(start), .x_flat(x_flat),
        .busy(busy_p), .done(done_p), .y_flat(y_port), .w_flat(w_bus), .b_flat(b_bus));
    always @(posedge clk) if (done && y_port !== y_flat) port_mismatches++;

    fc_seq_protocol_checker #(.IN(IN), .OUT(OUT)) u_checker (
        .clk(clk), .rst(rst), .start(start), .busy(busy), .done(done), .y_flat(y_flat));

    initial begin
        $readmemh("vectors/fc_x.hex", x_mem);
        $readmemh("vectors/fc_y.hex", y_exp);
        $readmemh("vectors/fc_weights.hex", w_mem);
        $readmemh("vectors/fc_bias.hex", b_mem);
        for (int k = 0; k < OUT*IN; k++) w_bus[8*k +: 8] = w_mem[k];
        for (int j = 0; j < OUT; j++)    b_bus[32*j +: 32] = b_mem[j];
        repeat (2) @(posedge clk);
        rst <= 0;
        for (int t = 0; t < N; t++) begin
            for (int i = 0; i < IN; i++) x_flat[8*i +: 8] = x_mem[t*IN + i];
            @(posedge clk) start <= 1;
            @(posedge clk) start <= 0;  // the DUT samples start on this edge
            t_start = $time;
            if (t % 10 == 3) begin              // R5: a stray start in the middle must be ignored
                repeat (5) @(posedge clk);
                start <= 1; @(posedge clk) start <= 0;
            end
            @(posedge done);
            cycles = ($time - t_start) / 10;  // clock period = 10 ns
            #1;                                     // let all outputs settle
            if (cycles != IN + 1) begin
                $display("LATENCY test %0d: %0d cycles, expected %0d", t, cycles, IN + 1);
                errors++;
            end
            for (int j = 0; j < OUT; j++)
                if (y_flat[8*j +: 8] !== y_exp[t*OUT + j]) begin
                    if (errors < 10)
                        $display("MISMATCH test %0d out %0d: got %0d expected %0d", t, j,
                                 $signed(y_flat[8*j +: 8]), $signed(y_exp[t*OUT + j]));
                    errors++;
                end
        end
        errors += u_checker.violations + port_mismatches;
        if (errors == 0)
            $display("PASS tb_int8_fc_seq: %0d vectors, %0d cycles each; ROM and port weights agree; protocol checker: 0 violations (%0d starts while busy ignored)",
                     N, IN + 1, u_checker.ignored_starts);
        else $display("FAIL tb_int8_fc_seq: %0d errors (%0d protocol violations, %0d ROM/port mismatches)",
                      errors, u_checker.violations, port_mismatches);
        $finish;
    end
endmodule
