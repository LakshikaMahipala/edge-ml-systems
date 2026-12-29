// Sends one frame as bytes: SOF (0xA5), LEN, TYPE, payload, CRC-8.
//
// The frame is copied when it is accepted (frame_valid && frame_ready), so the
// receiver may start overwriting its outputs with the next frame straight away.
// There is no queue: if a whole new frame arrives before this one has been sent, the
// receiver waits and misses the bytes after it. The host should wait for each reply.
// The CRC is updated as each byte is sent, instead of over the whole payload at once.
module uart_frame_tx #(
    parameter int MAX_PAYLOAD = 255
)(
    input  logic clk,
    input  logic rst,

    // Frame input
    input  logic       frame_valid,
    output logic       frame_ready,
    input  logic [7:0] frame_len,
    input  logic [7:0] frame_type,
    input  logic [MAX_PAYLOAD-1:0][7:0] frame_payload,

    // Byte stream output to UART TX
    output logic       tx_valid,
    input  logic       tx_ready,
    output logic [7:0] tx_byte
);
    typedef enum logic [2:0] {IDLE, SOF, LEN, TYPE, PAYLOAD, CRC} state_t;
    state_t st;

    logic [7:0] len_q, type_q, idx, crc_val;
    logic [MAX_PAYLOAD-1:0][7:0] payload_q;

    function automatic [7:0] crc8_byte(input [7:0] c, input [7:0] d);
        integer i;
        reg [7:0] r;
        reg fb;
        begin
            r = c;
            for (i=0; i<8; i=i+1) begin
                fb = r[7] ^ d[7-i];
                r  = {r[6:0], 1'b0};
                if (fb) r = r ^ 8'h07;
            end
            crc8_byte = r;
        end
    endfunction

    assign frame_ready = (st == IDLE);
    assign tx_valid    = (st != IDLE);

    always_comb begin
        case (st)
            SOF:     tx_byte = 8'hA5;
            LEN:     tx_byte = len_q;
            TYPE:    tx_byte = type_q;
            PAYLOAD: tx_byte = payload_q[idx];
            CRC:     tx_byte = crc_val;
            default: tx_byte = 8'h00;
        endcase
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            st      <= IDLE;
            idx     <= 0;
            crc_val <= 0;
        end else if (st == IDLE) begin
            if (frame_valid) begin
                len_q   <= frame_len;
                type_q  <= frame_type;
                payload_q <= frame_payload;
                idx     <= 0;
                crc_val <= 8'h00;
                st      <= SOF;
            end
        end else if (tx_ready) begin
            if (st == LEN || st == TYPE || st == PAYLOAD) crc_val <= crc8_byte(crc_val, tx_byte);
            case (st)
                SOF:     st <= LEN;
                LEN:     st <= TYPE;
                TYPE:    st <= (len_q == 0) ? CRC : PAYLOAD;
                PAYLOAD: begin
                    idx <= idx + 1'b1;
                    if (idx == len_q - 1'b1) st <= CRC;
                end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
