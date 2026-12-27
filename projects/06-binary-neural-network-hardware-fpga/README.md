# 06 · Binary neural-network hardware (FPGA)

*Binary neural network core: XNOR-popcount dot product in Verilog*

> The hardware trick behind binary neural networks: a 32-element multiply-accumulate replaced by one XNOR, one popcount and one add.

**Learning path: step 6 of 7** · [← 05 INT8 hardware on FPGA](../05-int8-neural-network-hardware-fpga) · [All projects](../../README.md) · [Next: 07 Analog gauge reader →](../07-analog-gauge-reader-on-esp32)

| You will learn | You need first |
|---|---|
| Quantization taken to 1 bit: why a ±1 dot product equals 2·popcount(XNOR) − n, how an adder-tree popcount works, and how a testbench catches a same-cycle corner case | Step 05 (INT8 hardware and its verification flow) |

**Status:** 🟢 Verified: golden model (5 pytest tests) and a random-stream RTL testbench (500 dot products of 256 bits) pass in CI · one handshake bug found and fixed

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

## Verification
- [`golden/bnn_ref.py`](golden/bnn_ref.py): bit-exact model, plus a test that XNOR-popcount equals the plain ±1 dot product for lengths 32–1024
- [`tb/tb_bnn_dot.sv`](tb/tb_bnn_dot.sv): 500 random 256-bit vectors plus all-agree (+256) and all-disagree (−256) cases, streamed with random stalls

## How to run
```bash
pip install numpy pytest
sudo apt install iverilog        # macOS: brew install icarus-verilog
make test   # pytest
make sim    # generate vectors + Icarus Verilog simulation
```

## Layout
```
rtl/      popcount32.v · xnor_popcount_dot.v · bnn_dot_top.v
tb/       tb_bnn_dot.sv (self-checking, random stalls)
golden/   bnn_ref.py · gen_vectors.py · tests
```

## Limitations and next steps
- [ ] Synthesis report with Yosys: LUTs for a 32-bit binary MAC vs an INT8 32-MAC
- [ ] Multi-neuron binary layer with a sign/threshold activation
- [ ] Wider words (64/128 bits per cycle) for higher throughput

---
[← 05 INT8 hardware on FPGA](../05-int8-neural-network-hardware-fpga) · [All projects](../../README.md) · [Next: 07 Analog gauge reader →](../07-analog-gauge-reader-on-esp32)
