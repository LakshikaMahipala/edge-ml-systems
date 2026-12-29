# edge-ml-systems

**Making neural networks run fast and small on real hardware: CPUs, microcontrollers, GPUs and FPGAs.**

[![CI](https://github.com/LakshikaMahipala/edge-ml-systems/actions/workflows/ci.yml/badge.svg)](https://github.com/LakshikaMahipala/edge-ml-systems/actions/workflows/ci.yml)

Seven projects, ordered as a learning path. Each one builds on the one before it: first learn to **measure**, then **deploy a small model**, then **quantize on a GPU**, then **write the GPU kernel yourself**, then **build the same maths in hardware**, then **push quantization to 1 bit**, and finally **combine everything in one edge-AI product**.

Every project states what was measured, how to reproduce it, and which results are verified and which are still pending.

## Learning path

| Step | Project | What you learn | Stack | Status |
|---|---|---|---|---|
| 01 | [**Measuring inference speed correctly**](projects/01-measuring-inference-speed) | How to measure inference correctly: warm-up, p50/p99, pre/post-processing breakdown, transfer cost, queueing | Python, PyTorch, ONNX Runtime, C++/OpenCV | ✅ Kaggle CPU: C++ preprocessing 1.74× faster, request only 1.06× (Amdahl) |
| 02 | [**Hand-gesture recognition on an ESP32**](projects/02-hand-gesture-recognition-on-esp32) | Train a small time-series model (TCN), quantize it to INT8, and deploy it on a microcontroller | TensorFlow, TFLite Micro, ESP32-S3 | ⚠️ trained and exported; data pipeline needs rework |
| 03 | [**GPU INT8 quantization with TensorRT**](projects/03-gpu-int8-quantization-with-tensorrt) | Post-training quantization on a GPU: calibration, accuracy cost, real speed-up | TensorRT 10, PyTorch, ONNX | ✅ T4: INT8 ResNet-18 9.9× TensorRT FP32; calibration study finds a MobileNetV3 collapse |
| 04 | [**Fast matrix multiplication in CUDA**](projects/04-fast-matrix-multiplication-in-cuda) | What happens under the hood: the GPU memory hierarchy, tiling, register blocking, roofline | CUDA C++, cuBLAS | ✅ T4: hand-written kernel reaches 99 % of cuBLAS at 1024² (51 % at 4096²) |
| 05 | [**INT8 neural-network hardware (FPGA)**](projects/05-int8-neural-network-hardware-fpga) | The same INT8 maths as custom hardware: requantization, area vs latency, bit-exact verification | SystemVerilog, Python | ✅ verified + synthesized: 128 vs 8 DSPs (parallel vs sequential); TFLite-style requant +0.8 dB |
| 06 | [**Binary neural-network hardware (FPGA)**](projects/06-binary-neural-network-hardware-fpga) | Quantization taken to 1 bit: a 32-element MAC becomes XNOR + popcount | Verilog, Python | ✅ binary dot: 158 LUTs, 0 DSPs vs 32 DSPs for INT8; 16-neuron layer with sign activation |
| 07 | [**Analog gauge reader on an ESP32 (capstone)**](projects/07-analog-gauge-reader-on-esp32) | A complete edge-AI product: camera → detection → reading on an ESP32-S3, measured with the tools from step 01 | Python, PyTorch, TFLite Micro | 📐 design ready · code not yet written |

**Status key:** ✅ measured results committed · 🟢 verified by automated tests/simulation · 🟡 implemented, hardware measurements pending · ⚠️ known problem documented in the project · 📐 design only

```
01 measure ──► 02 small model on MCU ──► 03 quantize on GPU ──► 04 GPU kernel by hand
                                                                          │
07 capstone ◄── 06 1-bit hardware ◄── 05 INT8 hardware (FPGA) ◄───────────┘
```

## How to use this repository
- **To learn:** follow the steps in order. Each project README starts with *what you learn* and *what you need first*, and ends with links to the previous and next step.
- **To review:** every README opens with its key result. Projects 05 and 06 run in CI on every push.

## Continuous integration
Every push runs:
- a syntax check of all Python code
- reference-model unit tests for both FPGA projects (pytest)
- RTL simulation of all five testbenches with Icarus Verilog (bit-exact comparison + cycle counts)

## Repository layout
```
projects/
  01-measuring-inference-speed/            measurement tools (+ tools/latency_budget.py, tools/macs_estimator_block.py)
  02-hand-gesture-recognition-on-esp32/
  03-gpu-int8-quantization-with-tensorrt/
  04-fast-matrix-multiplication-in-cuda/
  05-int8-neural-network-hardware-fpga/
  06-binary-neural-network-hardware-fpga/
  07-analog-gauge-reader-on-esp32/
.github/workflows/ci.yml            Python checks, reference-model tests, RTL simulation
```

## Skills
CUDA C++ · cuBLAS · TensorRT · ONNX · PyTorch · TensorFlow Lite Micro · SystemVerilog / Verilog · fixed-point arithmetic · Python (NumPy, pandas) · C/C++ · CMake · Git / GitHub Actions

---
**Author:** Lakshika Padmamali · Embedded Engineer · [GitHub](https://github.com/LakshikaMahipala)
