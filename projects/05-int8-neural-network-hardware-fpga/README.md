# 05 · INT8 neural-network hardware (FPGA)

*INT8 neural-network kernels in SystemVerilog*

> Fully-connected and depthwise-convolution layers built as INT8 hardware, checked bit-for-bit against a Python golden model.

**Learning path: step 5 of 7** · [← 04 Matrix multiplication in CUDA](../04-fast-matrix-multiplication-in-cuda) · [All projects](../../README.md) · [Next: 06 Binary NN hardware on FPGA →](../06-binary-neural-network-hardware-fpga)

| You will learn | You need first |
|---|---|
| Integer-only inference in hardware: int32 accumulation, requantization by shift-round-clip, the area vs latency trade-off, and bit-exact verification against a golden model | Steps 02–04 (INT8 maths, GEMM), Verilog/SystemVerilog basics |

**Status:** 🟢 Verified: golden model (10 pytest tests) and all four RTL testbenches pass in CI with Icarus Verilog

## Key result
| Testbench | Check | Result |
|---|---|---|
| `tb_fxp_ops` | **Exhaustive:** all 65,536 int8 input pairs for add and multiply | PASS |
| `tb_int8_fc` | 200 random vectors × 8 outputs | PASS |
| `tb_int8_fc_seq` | 200 vectors, latency exactly 17 cycles each | PASS |
| `tb_dwconv1d_int8` | 200 vectors × 120 outputs, exactly 480 cycles each | PASS |

## Problem
In steps 02 and 03, a library (TFLite, TensorRT) did the INT8 maths. On an FPGA or a custom chip there is no library: someone has to build the multipliers, accumulators and rounding logic, and prove that the hardware produces exactly the same integers as the model. This project does that for the two most common layer types.

## How it works

### 1. Integer-only layer
A float layer y = Wx + b becomes:
1. x and W are int8; each product fits in int16.
2. Products are summed in an **int32 accumulator**. For a 16-input layer the worst case is 16 × 128 × 128 = 262,144, far inside int32.
3. The bias is stored in accumulator units (int32) and added.
4. **Requantization** brings the int32 result back to int8 ([`rtl/fxp_pkg.sv`](rtl/fxp_pkg.sv)):

$$y = \mathrm{clip}\left(\left\lfloor\frac{acc + 2^{SHIFT-1}}{2^{SHIFT}}\right\rfloor, -128, 127\right)$$

Adding 2^(SHIFT−1) before the shift rounds to the nearest integer (half up).

**Worked example** (SHIFT = 8):
- acc = 1000 → (1000 + 128) >>> 8 = 1128 / 256 = 4.4 → **4**
- acc = 40000 → 40128 / 256 = 156.75 → clipped to **127**

**Design choice:** the scale is a power of two (2^−SHIFT), so requantization is a shift instead of a multiplication. This saves a multiplier but the scale can only be chosen in steps of 2×. Production libraries (TFLite Micro, CMSIS-NN) use a fixed-point multiplier plus a shift (M₀ · 2^−n) for finer control.

### 2. Area vs latency
| Module | Multipliers (16 → 8 layer) | Latency |
|---|---|---|
| [`int8_fc`](rtl/int8_fc.sv) (parallel) | 16 × 8 = **128** | 1 cycle (combinational) |
| [`int8_fc_seq`](rtl/int8_fc_seq.sv) (sequential) | **8** | IN + 1 = **17 cycles** |

The sequential version uses a small state machine (IDLE → MAC → FINISH). Each cycle it takes one input element and multiplies it with one column of W for all 8 outputs at once:

```systemverilog
MAC: begin
    for (int j = 0; j < OUT; j++)
        acc[j] <= acc[j] + x_cur * w_rom[j*IN + idx];
    if (idx == IN - 1) state <= FINISH;
    else idx <= idx + 1'b1;
end
```
16× fewer multipliers for 17× more cycles: the basic trade-off in every hardware accelerator.

### 3. Depthwise convolution
[`dwconv1d_int8`](rtl/dwconv1d_int8.sv) computes a MobileNet-style depthwise 1D convolution (one filter per channel) with a single multiplier: C · (L − K + 1) · (K + 1) cycles. The extra +1 per output is the requantize-and-store cycle.

## Verification flow
```
golden/int8_ref.py ──► golden/gen_vectors.py ──► vectors/*.hex + config.svh
 (bit-exact model,       (200 random vectors; the first two          │
  10 pytest tests)        are all-127 / all-−128 saturation cases)   ▼
                                         tb/*.sv ($readmemh, compare every output,
                                                  check exact cycle counts)
```
- The golden model also shows how a **float** layer becomes these integers (`quantize_fc_layer`): symmetric weight quantization, bias in accumulator units, smallest shift that avoids saturation.
- All sizes come from one generated `config.svh`, so the RTL, the testbench and the model cannot disagree.
- Every testbench is self-checking: it prints PASS or the first mismatch, and CI fails on a mismatch.

## Extra: UART link
[`uart/`](uart) contains a UART echo, a framed protocol with CRC-8 error checking, and a Python host client: the path for sending vectors to a real board.

## How to run
```bash
pip install numpy pytest
sudo apt install iverilog        # Icarus Verilog >= 11 (macOS: brew install icarus-verilog)
make test     # golden-model unit tests
make sim      # generate vectors and run all four testbenches
```

## Layout
```
rtl/      fxp_pkg.sv · fxp_ops.sv · int8_fc.sv · int8_fc_seq.sv · dwconv1d_int8.sv
tb/       one self-checking testbench per module
golden/   int8_ref.py (reference) · gen_vectors.py · test_int8_ref.py
uart/     uart_echo · uart_frame_protocol (CRC-8) · host_tools (Python client)
docs/     fixed-point and requantization · depthwise vs pointwise · latency and II
```

## Limitations and next steps
- [ ] Synthesize with Yosys for an FPGA (e.g. Artix-7 / iCE40) and report LUT / DSP / FF use for `int8_fc` vs `int8_fc_seq`
- [ ] Connect `int8_fc_seq` to the UART frame receiver for on-board inference from Python
- [ ] Double-buffered input so the next vector loads while the current one computes
- [ ] SystemVerilog assertions (e.g. `start` is ignored while busy)

---
[← 04 Matrix multiplication in CUDA](../04-fast-matrix-multiplication-in-cuda) · [All projects](../../README.md) · [Next: 06 Binary NN hardware on FPGA →](../06-binary-neural-network-hardware-fpga)
