# edge-ml-systems

**Making neural networks run fast and small on real hardware: CPUs, microcontrollers, GPUs and FPGAs.**

[![CI](https://github.com/LakshikaMahipala/edge-ml-systems/actions/workflows/ci.yml/badge.svg)](https://github.com/LakshikaMahipala/edge-ml-systems/actions/workflows/ci.yml)

Seven projects, ordered as a learning path. Each one builds on the one before it: first learn to **measure**, then **deploy a small model**, then **quantize on a GPU**, then **write the GPU kernel yourself**, then **build the same maths in hardware**, then **push quantization to 1 bit**, and finally **combine everything in one edge-AI product**.

Every project states what was measured, how to reproduce it, and which results are verified and which are still pending.

## Learning path

| Step | Project | What you learn | Stack | Status |
|---|---|---|---|---|
| 01 | [**Inference benchmark harness**](projects/01-inference-benchmark-harness) | How to measure inference correctly: warm-up, p50/p99, pre/post-processing breakdown, transfer cost, queueing | Python, PyTorch, ONNX Runtime, C++/OpenCV | 🟡 CPU tools verified |
| 02 | [**TinyML gesture recognition**](projects/02-tinyml-gesture-esp32) | Train a small time-series model (TCN), quantize it to INT8, and deploy it on a microcontroller | TensorFlow, TFLite Micro, ESP32-S3 | ⚠️ trained and exported; data pipeline needs rework |
| 03 | [**TensorRT FP32 / FP16 / INT8**](projects/03-tensorrt-int8-quantization) | Post-training quantization on a GPU: calibration, accuracy cost, real speed-up | TensorRT 10, PyTorch, ONNX | 🟡 pipeline complete · T4 results pending |
| 04 | [**CUDA SGEMM optimization**](projects/04-cuda-gemm-optimization) | What happens under the hood: the GPU memory hierarchy, tiling, register blocking, roofline | CUDA C++, cuBLAS | 🟡 code complete · T4 results pending |
| 05 | [**INT8 NN kernels in SystemVerilog**](projects/05-fpga-int8-kernels) | The same INT8 maths as custom hardware: requantization, area vs latency, bit-exact verification | SystemVerilog, Python | 🟢 verified in CI |
| 06 | [**Binary NN XNOR-popcount core**](projects/06-fpga-bnn-xnor-popcount) | Quantization taken to 1 bit: a 32-element MAC becomes XNOR + popcount | Verilog, Python | 🟢 verified in CI |
| 07 | [**Gauge reader (capstone)**](projects/07-gauge-reader) | A complete edge-AI product: camera → detection → reading on an ESP32-S3, measured with the tools from step 01 | Python, PyTorch, TFLite Micro | 📐 design ready · code not yet written |

**Status key:** ✅ measured results committed · 🟢 verified by automated tests/simulation · 🟡 implemented, hardware measurements pending · ⚠️ known problem documented in the project · 📐 design only

```
01 measure ──► 02 deploy small (MCU, INT8) ──► 03 quantize on GPU ──► 04 GPU kernel by hand
                                                                          │
07 capstone ◄── 06 1-bit hardware ◄── 05 INT8 hardware (FPGA) ◄───────────┘
```

## How to use this repository
- **To learn:** follow the steps in order. Each project README starts with *what you learn* and *what you need first*, and ends with links to the previous and next step.
- **To review:** every README opens with its key result. Projects 05 and 06 run in CI on every push.

## Continuous integration
Every push runs:
- a syntax check of all Python code
- golden-model unit tests for both FPGA projects (pytest)
- RTL simulation of all five testbenches with Icarus Verilog (bit-exact comparison + cycle counts)

## Repository layout
```
projects/
  01-inference-benchmark-harness/   measurement tools (+ tools/latency_budget.py, tools/macs_estimator_block.py)
  02-tinyml-gesture-esp32/
  03-tensorrt-int8-quantization/
  04-cuda-gemm-optimization/
  05-fpga-int8-kernels/
  06-fpga-bnn-xnor-popcount/
  07-gauge-reader/
.github/workflows/ci.yml            Python checks, golden-model tests, RTL simulation
```

## Skills
CUDA C++ · cuBLAS · TensorRT · ONNX · PyTorch · TensorFlow Lite Micro · SystemVerilog / Verilog · fixed-point arithmetic · Python (NumPy, pandas) · C/C++ · CMake · Git / GitHub Actions

---
**Author:** Lakshika Padmamali · Embedded Engineer · [GitHub](https://github.com/LakshikaMahipala)
