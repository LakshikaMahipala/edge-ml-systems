// Loopback: bytes -> uart_frame_rx -> uart_frame_tx -> bytes. Every byte that
// comes out must equal the byte that went in. Frames are sent back to back with
// different lengths; the last one has a wrong CRC and must be flagged.
`timescale 1ns/1ps
module tb_uart_frame_loopback;
    localparam int MAXP = 255;
    localparam int N_FRAMES = 5;

    logic clk = 0, rst = 1;
    always #5 clk = ~clk;

    logic       rx_valid = 0;
    logic [7:0] rx_byte = 0;
    logic       frame_valid, frame_ready, crc_ok;
    logic [7:0] frame_len, frame_type;
    logic [MAXP-1:0][7:0] frame_payload;
    logic       tx_valid, tx_ready = 1;
    logic [7:0] tx_byte;

    uart_frame_rx #(.MAX_PAYLOAD(MAXP)) u_rx (
        .clk(clk), .rst(rst), .rx_valid(rx_valid), .rx_byte(rx_byte),
        .frame_valid(frame_valid), .frame_ready(frame_ready),
        .frame_len(frame_len), .frame_type(frame_type),
        .frame_payload(frame_payload), .crc_ok(crc_ok));

    uart_frame_tx #(.MAX_PAYLOAD(MAXP)) u_tx (
        .clk(clk), .rst(rst), .frame_valid(frame_valid), .frame_ready(frame_ready),
        .frame_len(frame_len), .frame_type(frame_type), .frame_payload(frame_payload),
        .tx_valid(tx_valid), .tx_ready(tx_ready), .tx_byte(tx_byte));

    // CRC-8, polynomial 0x07, bit by bit
    function automatic [7:0] crc8(input [7:0] c, input [7:0] d);
        integer i;
        begin
            crc8 = c ^ d;
            for (i = 0; i < 8; i = i + 1) crc8 = crc8[7] ? ((crc8 << 1) ^ 8'h07) : (crc8 << 1);
        end
    endfunction

    logic [7:0] expected [0:1023];         // bytes the transmitter must send
    int n_exp = 0, n_got = 0, n_frames = 0, errors = 0;
    int lengths [0:N_FRAMES-1];

    // One byte every 4 clocks (a real UART is far slower)
    task send_byte(input logic [7:0] b);
        @(posedge clk) begin rx_valid <= 1; rx_byte <= b; end
        @(posedge clk) rx_valid <= 0;
        repeat (2) @(posedge clk);
    endtask

    task expect_byte(input logic [7:0] b);
        expected[n_exp] = b;
        n_exp = n_exp + 1;
    endtask

    task send_frame(input int len, input logic [7:0] typ, input logic bad_crc);
        logic [7:0] c, d;
        int k;
        c = crc8(crc8(8'h00, len[7:0]), typ);
        // the transmitter always sends a correct CRC
        expect_byte(8'hA5); expect_byte(len[7:0]); expect_byte(typ);
        for (k = 0; k < len; k = k + 1) begin
            d = 8'(k * 37 + typ);
            expect_byte(d);
            c = crc8(c, d);
        end
        expect_byte(c);
        send_byte(8'hA5); send_byte(len[7:0]); send_byte(typ);
        for (k = 0; k < len; k = k + 1) send_byte(8'(k * 37 + typ));
        send_byte(bad_crc ? ~c : c);
    endtask

    // Transmitter side: ready on 1 clock in 4, compare every accepted byte
    int tick = 0;
    always @(posedge clk) begin
        tick     <= tick + 1;
        tx_ready <= (tick % 4 == 0);
        if (!rst && tx_valid && tx_ready) begin
            if (tx_byte !== expected[n_got]) begin
                $display("MISMATCH byte %0d: got %02h, expected %02h", n_got, tx_byte, expected[n_got]);
                errors = errors + 1;
            end
            n_got = n_got + 1;
        end
    end

    // Receiver side: check header and CRC flag of every accepted frame
    always @(posedge clk) if (!rst && frame_valid && frame_ready) begin
        if (frame_len !== lengths[n_frames][7:0] || frame_type !== 8'(n_frames + 1)
            || crc_ok !== (n_frames != N_FRAMES - 1)) begin
            $display("MISMATCH frame %0d: len %0d, type %0d, crc_ok %b", n_frames, frame_len, frame_type, crc_ok);
            errors = errors + 1;
        end
        n_frames = n_frames + 1;
    end

    initial begin
        // Increasing lengths, so each frame finishes arriving after the previous one was sent.
        lengths[0] = 0; lengths[1] = 1; lengths[2] = 5; lengths[3] = 8; lengths[4] = 255;
        repeat (3) @(posedge clk);
        rst <= 0;
        for (int f = 0; f < N_FRAMES; f++) send_frame(lengths[f], 8'(f + 1), f == N_FRAMES - 1);
        repeat (1200) @(posedge clk);
        if (n_got != n_exp || n_frames != N_FRAMES) begin
            $display("MISMATCH: %0d of %0d bytes, %0d of %0d frames", n_got, n_exp, n_frames, N_FRAMES);
            errors = errors + 1;
        end
        if (errors == 0) $display("PASS tb_uart_frame_loopback: %0d frames, %0d bytes, bad CRC detected", n_frames, n_got);
        else             $display("FAIL tb_uart_frame_loopback: %0d errors", errors);
        $finish;
    end
endmodule
