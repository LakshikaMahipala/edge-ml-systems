# 05 · INT8 neural-network hardware (FPGA)

*INT8 neural-network kernels in SystemVerilog*

> Fully-connected and depthwise-convolution layers built as INT8 hardware, checked bit-for-bit against a Python reference model.

**Learning path: step 5 of 7** · [← 04 Matrix multiplication in CUDA](../04-fast-matrix-multiplication-in-cuda) · [All projects](../../README.md) · [Next: 06 Binary NN hardware on FPGA →](../06-binary-neural-network-hardware-fpga)

| You will learn | You need first |
|---|---|
| Integer-only inference in hardware: int32 accumulation, requantization by shift-round-clip, the area vs latency trade-off, and bit-exact verification against a reference model | Steps 02–04 (INT8 maths, GEMM), Verilog/SystemVerilog basics |

**Status:** ✅ Verified and synthesized: reference model (18 pytest tests), five RTL testbenches with a protocol checker, synthesis for Xilinx 7-series and Lattice ECP5 (Yosys + nextpnr), and a requantization accuracy study

## Key result
| Testbench | Check | Result |
|---|---|---|
| `tb_fxp_ops` | **Exhaustive:** all 65,536 int8 input pairs for add and multiply | PASS |
| `tb_int8_fc` | 200 random vectors × 8 outputs; ROM weights and run-time-port weights agree | PASS |
| `tb_int8_fc_seq` | 200 vectors, exactly 17 cycles each; protocol checker (6 rules), 20 stray `start` pulses ignored | PASS |
| `tb_dwconv1d_int8` | 200 vectors × 120 outputs, exactly 480 cycles each | PASS |
| `tb_requant_m0` | TFLite-style requantization, 2,000 cases incl. int32 extremes, bit-exact | PASS |

**Area vs latency, measured** (Yosys, Xilinx 7-series): the parallel 16→8 layer uses **128 DSP48 blocks** for one vector per clock; the sequential one uses **8 DSP48 blocks** for one vector every 17 clocks. A TFLite-style requantizer improves output SQNR by a median **0.8 dB** (up to 3.9 dB) over a power-of-two shift, at the cost of **4 DSP48 blocks** and a 3× lower unpipelined clock.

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
reference/int8_ref.py ──► reference/gen_vectors.py ──► vectors/*.hex + config.svh
 (bit-exact model,       (200 random vectors; the first two          │
  10 pytest tests)        are all-127 / all-−128 saturation cases)   ▼
                                         tb/*.sv ($readmemh, compare every output,
                                                  check exact cycle counts)
```
- The reference model also shows how a **float** layer becomes these integers (`quantize_fc_layer`): symmetric weight quantization, bias in accumulator units, smallest shift that avoids saturation.
- All sizes come from one generated `config.svh`, so the RTL, the testbench and the model cannot disagree.
- Every testbench is self-checking: it prints PASS or the first mismatch, and CI fails on a mismatch.

## Synthesis results
All inputs and outputs are registered in thin wrappers ([`synth/wrappers.sv`](synth/wrappers.sv)), and the weights come from a run-time register file (`W_FROM_PORT = 1`). With ROM weights the tools would fold the constants into the multipliers and the numbers would not describe a real accelerator. Flow: sv2v → Yosys 0.33 (`synth_xilinx`, `synth_ecp5`) → nextpnr-ecp5 out of context on an LFE5U-85F. Script: [`synth/run_synth.py`](synth/run_synth.py); data: [`results/synthesis/synthesis.csv`](results/synthesis/synthesis.csv).

| Design | Xilinx LUT | Xilinx FF | DSP48E1 | ECP5 LUT4 | ECP5 MULT18 | ECP5 Fmax | Throughput |
|---|---|---|---|---|---|---|---|
| FC 16→8, fully parallel | 176 | 64* | **128** | 11,784 | 128 | not routed** | 1 vector / clock |
| FC 16→8, sequential | 771 | 1,679 | **8** | 1,630 | 8 | 62.4 MHz | 1 vector / 17 clocks = 3.7 M/s |
| INT8 32-element dot product | 22 | 8* | 32 | 2,012 | 32 | 34.8 MHz | 1 dot / clock |
| Requantize: power-of-two shift | 22 | 33 | 0 | 36 | 0 | 95.9 MHz | |
| Requantize: M0 × 2⁻ⁿ (TFLite-style) | 249 | 13* | 4 | 552 | 4 | 33.6 MHz | |

\* Xilinx flip-flop counts are low where Yosys packed the input registers into the DSP48 blocks (their A/B registers).
\*\* nextpnr-ecp5 did not finish placing the 128-multiplier parallel layer within 25 minutes on a 2-core machine; its synthesis numbers are complete, its Fmax is not reported.

**What the numbers show**
1. **Area vs latency is a factor of 16 in DSPs.** Parallel: 128 DSPs, 1 vector per clock. Sequential: 8 DSPs, 1 vector per 17 clocks. The sequential layer pays instead in LUTs (771 vs 176) for the 16:1 multiplexers that pick one weight column per cycle from the register file.
2. **The weight storage dominates the flip-flops** of the sequential design: 1,024 weight bits + 256 bias bits + 128 input bits of its 1,679 FFs. In a real accelerator the weights would sit in block RAM.
3. **All clocks are modest** (34–96 MHz on ECP5) because nothing is pipelined: a full int8 multiply plus a 32-bit add tree, or a 32 × 32 multiply plus rounding, happens in one cycle. Inserting pipeline registers would raise Fmax at the cost of latency; that is the next step.
4. **The TFLite-style requantizer costs 4 DSPs** (a 32 × 32 multiply) and limits the clock to 33.6 MHz unpipelined, against 96 MHz for the shift. The accuracy study below says when that is worth it.

## Requantization: power-of-two shift vs TFLite-style M0 × 2⁻ⁿ
The kernels above requantize with a shift, so the output scale can only be a power of two. TFLite instead writes the real multiplier as M = M0 · 2⁻³¹ · 2⁻ⁿ with a 31-bit M0, so any scale can be used ([`fxp_pkg::requant_int8_m0`](rtl/fxp_pkg.sv), bit-exact against [`int8_ref.requant_int8_m0`](reference/int8_ref.py); ties round half up instead of TFLite's half away from zero, which differs only on exact ties).

**Study** ([`reference/requant_study.py`](reference/requant_study.py)): 500 random FC layers (64 → 16, float weights, ReLU inputs), same int8 inputs and weights for both paths, compared with the float output.

| | Power-of-two shift (this project) | M0 × 2⁻ⁿ |
|---|---|---|
| Median SQNR vs float | 36.3 dB | **37.1 dB** |
| Median SQNR of the requantization step alone | 39.8 dB | **41.9 dB** |
| Layers where M0 is better | | 96 % |
| Largest gain | | 3.9 dB |

![Requantization study](results/requant_study/requant_study.png)

**Why:** the shift must round the ideal output scale **up** to the next power of two (otherwise outputs saturate), so the scale is 1–2× too coarse and only part of the int8 range is used (median 79 %). Each factor of 2 costs one bit, about 6 dB of requantization SQNR. The gain therefore grows with how far the ideal scale is from a power of two (left plot). The overall SQNR gain is smaller than the requantization gain because the int8 inputs and weights add the same noise to both paths.

**Double rounding:** M0 × 2⁻ⁿ rounds twice (after the Q31 multiply and after the shift), so even for an exact power-of-two scale it can differ by 1 LSB from a single shift, in 0.3 % of cases (checked in the unit tests).

## Protocol checker and assertions
[`tb/fc_seq_protocol_checker.sv`](tb/fc_seq_protocol_checker.sv) runs inside the `int8_fc_seq` testbench and checks six rules on every clock: idle after reset, `done` is a one-cycle pulse, never `busy` and `done` together, exactly IN + 1 cycles from an accepted `start` to `done`, a `start` while busy is ignored (the testbench sends 20 of them), and `y_flat` changes only with `done`. **Negative test:** with a deliberately broken copy of the RTL that restarts on `start`, the checker reports the latency violation, so it can actually fail. The same rules as SystemVerilog Assertions, with cover points, for simulators that support SVA: [`sva/int8_fc_seq_sva.sv`](sva/int8_fc_seq_sva.sv).

## Extra: UART link
[`uart/`](uart) contains a UART echo, a framed protocol with CRC-8 error checking, and a Python host client: the path for sending vectors to a real board. Both are simulated in CI (`make uart`): the echo returns every byte, and the frame loopback sends 5 frames (0 to 255 payload bytes, one with a wrong CRC). There is no frame queue, so the host should wait for each reply.

## How to run
```bash
pip install numpy pytest
sudo apt install iverilog        # Icarus Verilog >= 11 (macOS: brew install icarus-verilog)
make test     # reference-model unit tests (18)
make sim      # generate vectors and run all five testbenches
make uart     # simulate the UART echo and the framed protocol

# synthesis (needs sv2v, yosys, nextpnr-ecp5; about 10 minutes)
python synth/run_synth.py
# requantization accuracy study (about 1 minute)
cd reference && python requant_study.py --layers 500
```

## Layout
```
rtl/      fxp_pkg.sv (shift and M0 requantization) · fxp_ops.sv · int8_fc.sv · int8_fc_seq.sv · dwconv1d_int8.sv
tb/       self-checking testbenches · fc_seq_protocol_checker.sv
sva/      SystemVerilog Assertions for int8_fc_seq
synth/    synthesis wrappers + run_synth.py (Xilinx 7-series, ECP5 + nextpnr)
results/  synthesis.csv · requant_study (CSV, summary, plot)
reference/ int8_ref.py (reference) · gen_vectors.py · test_int8_ref.py · requant_study.py
uart/     uart_echo · uart_frame_protocol (CRC-8) · host_tools (Python client)
docs/     fixed-point and requantization · depthwise vs pointwise · latency and II
```

## Limitations and next steps
- [x] Synthesis with Yosys: LUT / FF / DSP for parallel vs sequential, plus ECP5 Fmax
- [x] TFLite-style requantization (M0 × 2⁻ⁿ), bit-exact, with an accuracy study
- [x] Protocol checker (6 rules) and SVA file
- [ ] Pipeline the multiply and add tree to raise Fmax; route the parallel layer on a faster machine
- [ ] Weights in block RAM instead of registers
- [ ] Connect `int8_fc_seq` to the UART frame receiver for on-board inference

---
[← 04 Matrix multiplication in CUDA](../04-fast-matrix-multiplication-in-cuda) · [All projects](../../README.md) · [Next: 06 Binary NN hardware on FPGA →](../06-binary-neural-network-hardware-fpga)
