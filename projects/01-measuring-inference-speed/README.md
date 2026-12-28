# 01 · Measuring inference speed correctly

*Inference Benchmark Harness*

> Tools for measuring ML inference correctly: warm-up, p50/p90/p99 latency, throughput, pre-/post-processing breakdown, host↔device transfer cost and queueing effects. Works with PyTorch and ONNX Runtime.

**Learning path: step 1 of 7** · [All projects](../../README.md) · [Next: 02 Gesture recognition on ESP32 →](../02-hand-gesture-recognition-on-esp32)

| You will learn | You need first |
|---|---|
| Why one "average latency" number is misleading; percentiles; where time really goes in an inference request; why tail latency explodes under load | Python, basic PyTorch |

**Status:** ✅ End-to-end study measured on Kaggle CPU (Intel Xeon 2.0 GHz, 4 vCPUs) · CPU tools verified (timer self-test, M/M/1 queue simulation, transfer-budget model)

## Key result
M/M/1 queue simulation, 20 ms service time, 30 requests/s (60 % utilisation):

| | Theory | Simulation |
|---|---|---|
| Mean | 50 ms | 50 ms |
| p50 | 34.7 ms | 34 ms |
| p90 | 115 ms | 112 ms |
| p99 | 230 ms | 250 ms |

Even at 60 % load, the slowest 1 % of requests wait about 7× longer than the median. (The small p99 gap is sampling noise in the tail.)

## Problem
A single average hides most of what matters. Ten requests of 80–120 ms plus one of 900 ms average 177 ms, yet no request took 177 ms. Users feel the **tail** (p99), and on edge devices pre-processing, copies and queueing often cost more than the model itself.

## How it works
**1. Percentiles, not averages.** Every tool warms up first (caches, JIT, clocks), then times many iterations and reports p50 / p90 / p99 and throughput.

**2. Breakdown.** One request = load → pre-process → copy in → compute → copy out → post-process. Each stage is timed separately, because speeding up compute only helps if compute dominates (Amdahl's law):

$$S = \frac{1}{(1-p) + p/s}$$

If inference is 60 % of the time (p = 0.6) and an accelerator makes it 10× faster (s = 10), the whole request is only 2.17× faster. [`tools/latency_budget.py`](tools/latency_budget.py) computes this bound from measured stage times.

**3. Queueing.** With Poisson arrivals (rate λ) and exponential service (rate μ), response time is exponential with rate μ − λ, so

$$t_p = \frac{-\ln(1-p)}{\mu - \lambda}$$

μ = 50/s, λ = 30/s → p99 = ln(100) / 20 = 230 ms. As λ approaches μ, every percentile goes to infinity.

**4. Transfer budget.** A 1×3×224×224 float32 tensor is 602,112 bytes. Over PCIe Gen3 x16 (~12 GB/s) that is ~0.05 ms, small for one image but significant for big batches and small models.

## Tools

| Tool | Answers |
|---|---|
| `run_timer_selftest.py` | Is the timer trustworthy (warm-up, percentiles)? |
| `run_pytorch_benchmark.py`, `run_onnxruntime_benchmark.py` | Latency and throughput of a model on CPU or GPU |
| `run_latency_sweep.py` | How latency scales with input size and batch |
| `run_profile_pytorch.py` | Which operators dominate the time? |
| `run_preproc_speedup.py`, `cpp_preproc/` | Python vs C++/SIMD image pre-processing (OpenCV + pybind11) |
| `run_transfer_budget_demo.py` | When does host↔device copying dominate? |
| `run_queue_sim.py` | How p99 grows with utilisation (M/M/1) |
| `run_streaming_benchmark.py`, `run_video_decode_benchmark.py` | End-to-end camera/video pipelines |
| `tools/latency_budget.py` | Best possible speed-up from an accelerator, given stage times |
| `tools/macs_estimator_block.py` | MAC count of a conv block |

## Main study: where does the time go?
[`run_end_to_end_study.py`](run_end_to_end_study.py) times one image request end to end (JPEG decode → preprocess → ResNet-18 → softmax + top-5) for three preprocessing paths that produce the same tensor:

| Path | How |
|---|---|
| `pil` | PIL decode + torchvision transforms (the usual Python baseline) |
| `opencv` | OpenCV-Python decode + NumPy normalisation |
| `cpp` | OpenCV C++ decode + AVX2 normalisation through a pybind11 extension ([`cpp_preproc/`](cpp_preproc)) |

It first checks that all paths give the same tensor (C++ vs OpenCV-Python: max difference 2 × 10⁻⁷), then reports mean / p50 / p90 / p99 per stage, each stage's share of the request, and the speed-up of each path.

**Results** (Kaggle CPU, Intel Xeon @ 2.0 GHz, 4 vCPUs, PyTorch 2.11 with 4 threads, 300 requests after 20 warm-up; raw data in [`results/e2e_kaggle/`](results/e2e_kaggle), executed notebook: [`run_on_kaggle_executed.ipynb`](results/e2e_kaggle/run_on_kaggle_executed.ipynb)):

| Path | Preprocess p50 | Inference p50 | Postprocess p50 | End-to-end p50 | End-to-end p99 | Preprocess share | Preprocess speed-up |
|---|---|---|---|---|---|---|---|
| PIL + torchvision | 5.03 ms | 30.53 ms | 0.07 ms | 35.65 ms | 41.89 ms | 14.1 % | 1.00× |
| OpenCV-Python | 3.40 ms | 31.00 ms | 0.07 ms | 34.53 ms | 43.95 ms | 9.9 % | 1.48× |
| **C++ (OpenCV + AVX2)** | **2.90 ms** | 30.51 ms | 0.07 ms | **33.50 ms** | 43.84 ms | 8.7 % | **1.74×** |

![Breakdown](results/e2e_kaggle/breakdown.png)

**Tensor check:** C++ and OpenCV-Python give the same tensor (max difference 6 × 10⁻⁸); PIL differs by up to 0.07 because its bilinear resize filters differently.

**What the numbers show (Amdahl's law in practice)**
1. **C++ makes preprocessing 1.74× faster, but the request only 1.06× faster** (35.65 → 33.50 ms), because preprocessing is just 14 % of the request. With p = 0.141 and s = 1.74, Amdahl predicts 1 / (0.859 + 0.141/1.74) = 1.064×, exactly what was measured.
2. **Inference is 86–91 % of the time on this CPU**, so the next gains must come from the model (INT8, a smaller network, ONNX Runtime), not from preprocessing.
3. **C++ beats OpenCV-Python by only 15 %** (3.40 → 2.90 ms): OpenCV-Python already runs C++ inside; the remaining gain is the AVX2 normalisation and fewer NumPy temporaries. Most of the preprocessing time is JPEG decoding.
4. **p99 is 20–30 % above p50** for every path: the tail comes from inference (PyTorch thread scheduling on shared vCPUs), not preprocessing.

## How to run
**On Kaggle (recommended):** open [`notebooks/run_on_kaggle.ipynb`](notebooks/run_on_kaggle.ipynb), Accelerator = None, Internet = on, Run All.

Locally:
```bash
# build the C++ extension (needs OpenCV C++ headers, e.g. apt install libopencv-dev)
pip install pybind11
cmake -S cpp_preproc -B cpp_preproc/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-O3 -mavx2 -mfma" -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build cpp_preproc/build -j
PYTHONPATH=cpp_preproc/build python run_end_to_end_study.py --out results/e2e --threads 4
```
Other tools:
```bash
pip install -r projects/01-measuring-inference-speed/requirements.txt
python projects/01-measuring-inference-speed/run_timer_selftest.py
python projects/01-measuring-inference-speed/run_queue_sim.py --service_ms 20 --arrival_rps 30
python projects/01-measuring-inference-speed/run_pytorch_benchmark.py --model resnet18 --device cpu --input_size 224 --warmup 20 --iters 100 --save_json
```
All other tools: [`docs/all_commands.md`](docs/all_commands.md). Outputs go to `results/`.

## Tested environment
| Component | Version |
|---|---|
| Python | 3.13 |
| OpenCV (C++, for `cpp_preproc`) | 4.6.0 (`libopencv-dev`) |
| opencv-python | 5.0.0 |
| pybind11 | 3.1.0 |
| CMake | ≥ 3.16 (tested 3.31) |
| Compiler flags | `-O3 -mavx2 -mfma` (AVX2 normalisation path) |

PyTorch / torchvision versions, CPU model and thread count of each run are written to `results/<run>/environment.json`. Dependencies: [`requirements.txt`](requirements.txt).

## Layout
```
run_*.py        one command-line tool per question (table above)
src/            timer, inference wrappers, pipeline, queue, transfer model, reporting
cpp_preproc/    C++/OpenCV pre-processing with Python bindings
tools/          latency budget and MAC estimator
toolchains/     aarch64 / armv7 cross-compilation
docker/         reproducible environment
docs/           methodology, metrics, glossary, profiling and streaming notes, all commands
results/        committed measurements
```

## Limitations and next steps
- [x] End-to-end study results from Kaggle (breakdown plot, stage table, speed-ups)
- [ ] Repeat with ONNX Runtime and an INT8 model, where inference is smaller and preprocessing matters more
- [x] Fix the C++ extension so it builds (a stray string literal in `preproc.cpp`, a missing `pybind11::literals` in the bindings)
- [ ] Run the PyTorch vs ONNX Runtime comparison and add the table here

---
[All projects](../../README.md) · [Next: 02 Gesture recognition on ESP32 →](../02-hand-gesture-recognition-on-esp32)
