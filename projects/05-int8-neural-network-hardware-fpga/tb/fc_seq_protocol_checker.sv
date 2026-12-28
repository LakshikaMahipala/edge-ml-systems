`timescale 1ns/1ps
// Protocol checker for int8_fc_seq, written with plain always blocks so that it runs in
// Icarus Verilog. The same rules as SystemVerilog Assertions are in sva/int8_fc_seq_sva.sv.
//   R1  one cycle after reset: busy = 0 and done = 0
//   R2  done is a single-cycle pulse
//   R3  busy = 0 whenever done = 1
//   R4  an accepted start (start && !busy) is followed by done exactly IN + 1 cycles later
//       (done is driven at clock edge IN + 1 after the accepting edge, so it is sampled at edge IN + 2)
//   R5  start while busy is ignored (it must not restart or delay the running computation)
//   R6  y_flat changes only in the cycle where done goes high
module fc_seq_protocol_checker #(parameter int IN = 16, parameter int OUT = 8) (
    input logic clk, rst, start, busy, done,
    input logic [OUT*8-1:0] y_flat
);
    int violations = 0, accepted = 0, ignored_starts = 0, count;
    logic prev_rst = 1, prev_done = 0, running = 0;
    logic [OUT*8-1:0] prev_y;

    task automatic fail(input string rule);
        violations++;
        if (violations <= 10) $display("CHECKER %s violated at %0t", rule, $time);
    endtask

    always @(posedge clk) begin
        if (prev_rst && !rst && (busy || done)) fail("R1 reset state");
        if (!rst) begin
            if (done && prev_done) fail("R2 done longer than one cycle");
            if (done && busy) fail("R3 busy while done");
            if (!done && y_flat !== prev_y && !prev_rst) fail("R6 y_flat changed without done");
            if (running) begin
                count++;
                if (start) ignored_starts++;                   // R5: must have no effect
                if (done) begin
                    if (count != IN + 2) fail("R4/R5 latency");
                    running = 0;
                end
            end
            if (start && !busy && !running) begin running = 1; count = 0; accepted++; end
        end
        prev_rst <= rst; prev_done <= done; prev_y <= y_flat;
    end
endmodule
