# 06 · Binary neural-network hardware (FPGA)

*Binary neural network core: XNOR-popcount dot product in Verilog*

> The hardware trick behind binary neural networks: a 32-element multiply-accumulate replaced by one XNOR, one popcount and one add.

**Learning path: step 6 of 7** · [← 05 INT8 hardware on FPGA](../05-int8-neural-network-hardware-fpga) · [All projects](../../README.md) · [Next: 07 Analog gauge reader →](../07-analog-gauge-reader-on-esp32)

| You will learn | You need first |
|---|---|
| Quantization taken to 1 bit: why a ±1 dot product equals 2·popcount(XNOR) − n, how an adder-tree popcount works, and how a testbench catches a same-cycle corner case | Step 05 (INT8 hardware and its verification flow) |

**Status:** ✅ Verified and synthesized: reference model (9 pytest tests); dot core and a 16-neuron binary layer with sign activation, each simulated for 32-, 64- and 128-bit words; synthesis for Xilinx 7-series and ECP5, compared with the INT8 core of step 05 · one handshake bug found and fixed

## Key result
A 32-element **binary** dot product needs **158 LUTs and no DSP blocks** (Xilinx 7-series) and runs at **70.9 MHz** on ECP5. The **INT8** dot product of the same length needs **32 DSP blocks** (ECP5: 2,012 LUT4 + 32 multipliers) and reaches only **34.8 MHz**.

## Problem
In step 05, every weight needed an 8-bit multiplier. Binary neural networks (BNNs) go further: weights and activations are only −1 or +1, stored as one bit each. Memory shrinks 32× compared with float32, and multiplications disappear. The cost is accuracy, which is why the first and last layers of a BNN are usually kept in INT8.

## How it works

### 1. The maths
Store +1 as bit 1 and −1 as bit 0. For two such vectors of length n, each product aᵢwᵢ is +1 when the bits agree and −1 when they differ. XNOR gives 1 exactly when bits agree, so:

$$a \cdot w = (\text{agree}) - (\text{disagree}) = p - (n - p) = 2p - n, \qquad p = \mathrm{popcount}(\mathrm{XNOR}(a, w))$$

**Worked example** (n = 8):

| | bits | values |
|---|---|---|
| a | `1 1 0 1 0 0 1 1` | +1 +1 −1 +1 −1 −1 +1 +1 |
| w | `1 0 0 1 1 0 1 0` | +1 −1 −1 +1 +1 −1 +1 −1 |
| XNOR | `1 0 1 1 0 1 1 0` | popcount p = 5 |

dot = 2 · 5 − 8 = **2**. Multiplying the ±1 values directly: +1 −1 +1 +1 −1 +1 +1 −1 = 2. ✓

### 2. Popcount as an adder tree
[`popcount32.v`](rtl/popcount32.v) counts the 1s in 32 bits in 5 levels: 16 sums of bit pairs (2 bits each) → 8 sums (3 bits) → 4 (4 bits) → 2 (5 bits) → 1 (6 bits, maximum 32). Delay grows with log₂(n) = 5 levels instead of n for a chain of adders.

### 3. Streaming the vector
[`xnor_popcount_dot.v`](rtl/xnor_popcount_dot.v) takes one 32-bit word of a and w per cycle and accumulates `2·popcount − 32`. A 256-bit dot product takes 8 words = 8 cycles.

| Signal | Meaning |
|---|---|
| `start` | clear the accumulator |
| `word_valid` | a and w words are valid this cycle |
| `last_word` | this is the final word |
| `done`, `acc_out` | registered result, one cycle after the last word |

**Cost:** a 32-element binary MAC needs 32 XNOR gates, a popcount tree and one adder: a few dozen LUTs. The INT8 version from step 05 would need 32 multipliers (DSP slices).

### 4. The bug the testbench caught
If `start` and the first `word_valid` arrived in the **same cycle**, the first word was added to the *previous* result instead of to zero. The fix:

```verilog
acc <= (start ? 32'sd0 : acc) + contrib;
```
The testbench now deliberately sends `start` together with the first word, and inserts random stalls between words.

### 5. A binary layer with sign activation
[`bnn_layer.v`](rtl/bnn_layer.v) puts N_NEURONS dot cores side by side on the same input stream and turns each result into one bit:

$$\text{out}_j = \begin{cases} 1 \;(+1) & \text{if } \text{dot}_j \ge \theta_j \\ 0 \;(-1) & \text{otherwise} \end{cases}$$

The threshold θⱼ folds batch normalisation and the sign function into one comparison, which is how binary networks are deployed. The output bits are packed like an input word, so they can feed the next binary layer directly.

### 6. Wider words
The core now accepts any word width that is a multiple of 32 (one popcount tree per 32 bits, then a sum). A 256-bit dot product takes 8 cycles at 32 bits, 4 at 64 and 2 at 128.

## Synthesis: binary vs INT8
Same flow as [step 05](../05-int8-neural-network-hardware-fpga#synthesis-results) (sv2v → Yosys → nextpnr-ecp5, registered inputs). Data: [`results/synthesis/synthesis.csv`](results/synthesis/synthesis.csv).

| Design | Xilinx LUT | Xilinx FF | DSP48E1 | ECP5 LUT4 | ECP5 MULT18 | ECP5 Fmax | Elements per clock |
|---|---|---|---|---|---|---|---|
| Binary dot, 32-bit words | 158 | 132 | **0** | 272 | 0 | **70.9 MHz** | 32 |
| Binary dot, 64-bit words | 263 | 196 | 0 | 471 | 0 | 57.3 MHz | 64 |
| Binary dot, 128-bit words | 431 | 324 | 0 | 849 | 0 | 49.2 MHz | 128 |
| Binary layer, 16 neurons, 32-bit words | 2,850 | 2,101 | 0 | 4,585 | 0 | 58.2 MHz | 512 |
| *INT8 dot, 32 elements (step 05)* | 22 | 8* | *32* | *2,012* | *32* | *34.8 MHz* | 32 |

\* the INT8 input registers were packed into the DSP blocks.

**What the numbers show**
1. **No multipliers at all.** The binary core replaces 32 DSP blocks with about 160 LUTs. On ECP5, where the comparison is in the same units, it needs 7× fewer LUT4s than the INT8 dot (272 vs 2,012, plus the INT8 dot's 32 multipliers) and runs 2× faster (70.9 vs 34.8 MHz).
2. **Wider words scale well:** 4× the bits per clock (32 → 128) costs 2.7× the LUTs and 31 % of the clock, so throughput rises from 2.3 to 6.3 G binary MACs/s (bits per clock × Fmax).
3. **A 16-neuron layer is about 16 dot cores** (2,850 LUTs ≈ 16 × 158 + threshold comparators): area grows linearly with neurons, and with no DSPs it fits where DSP blocks are scarce.
4. **The price is accuracy, not hardware**: binary networks lose accuracy on hard tasks, which is why first and last layers usually stay INT8.

## Verification
- [`reference/bnn_ref.py`](reference/bnn_ref.py): bit-exact model, plus a test that XNOR-popcount equals the plain ±1 dot product for lengths 32–1024
- [`tb/tb_bnn_dot.sv`](tb/tb_bnn_dot.sv): 500 random 256-bit vectors plus all-agree (+256) and all-disagree (−256) cases, streamed with random stalls, for 32-, 64- and 128-bit words
- [`tb/tb_bnn_layer.sv`](tb/tb_bnn_layer.sv): 100 input vectors through 16 neurons; every dot product and every sign bit compared with [`bnn_ref.binary_layer`](reference/bnn_ref.py), for all three word widths

## How to run
```bash
pip install numpy pytest
sudo apt install iverilog        # macOS: brew install icarus-verilog
make test   # pytest (9 tests)
make sim    # vectors + simulation of the dot core and the layer, for 32/64/128-bit words
python synth/run_synth.py   # synthesis (needs sv2v, yosys, nextpnr-ecp5)
```

## Layout
```
rtl/      popcount32.v · xnor_popcount_dot.v (any multiple of 32 bits) · bnn_layer.v (sign activation) · bnn_dot_top.v
tb/       tb_bnn_dot.sv (random stalls) · tb_bnn_layer.sv
synth/    synthesis wrappers + run_synth.py
results/  synthesis.csv
reference/ bnn_ref.py · gen_vectors.py · tests
```

## Limitations and next steps
- [x] Synthesis: binary dot vs INT8 32-MAC (LUT / FF / DSP, ECP5 Fmax)
- [x] Multi-neuron binary layer with sign (threshold) activation
- [x] Wider words: 64 and 128 bits per cycle
- [ ] Train a small binary network (e.g. on MNIST) and run its hidden layers on `bnn_layer`
- [ ] Pipeline the popcount tree to raise Fmax

---
[← 05 INT8 hardware on FPGA](../05-int8-neural-network-hardware-fpga) · [All projects](../../README.md) · [Next: 07 Analog gauge reader →](../07-analog-gauge-reader-on-esp32)
