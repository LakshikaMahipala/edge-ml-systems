// SystemVerilog Assertions for int8_fc_seq (same rules as tb/fc_seq_protocol_checker.sv).
// For simulators with SVA support (VCS, Questa, Xcelium; Verilator partly):
//     bind int8_fc_seq int8_fc_seq_sva #(.IN(IN)) u_sva (.*);
module int8_fc_seq_sva #(parameter int IN = 16) (
    input logic clk, rst, start, busy, done
);
    default clocking cb @(posedge clk); endclocking
    default disable iff (rst);

    // R1: reset leaves the block idle
    a_reset_idle:   assert property ($fell(rst) |-> !busy && !done);
    // R2: done is a one-cycle pulse
    a_done_pulse:   assert property (done |=> !done);
    // R3: never busy while done
    a_done_idle:    assert property (done |-> !busy);
    // R4: accepted start -> done exactly IN + 1 cycles later, and not earlier.
    //     done is driven at edge IN + 1, so its sampled value is 0 for IN + 1 edges, then 1.
    a_latency:      assert property (start && !busy |-> ##1 (!done)[*IN+1] ##1 done);
    // R5: a start while busy does not restart the block (busy stays high until done)
    a_ignore_start: assert property (start && busy && !done |=> busy || done);

    // Coverage: make sure the tests really exercise these situations
    c_start_while_busy: cover property (start && busy);
    c_back_to_back:     cover property (done ##1 start);
endmodule
