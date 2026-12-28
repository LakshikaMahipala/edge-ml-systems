# 03 · GPU INT8 quantization with TensorRT

*TensorRT FP32 / FP16 / INT8: accuracy vs speed on an affordable GPU*

> How much faster does INT8 TensorRT make a CNN on an NVIDIA T4, and how much accuracy does it cost? Measured end to end, from a PyTorch model to a calibrated INT8 engine, on a real labelled dataset.

**Learning path: step 3 of 7** · [← 02 Gesture recognition on ESP32](../02-hand-gesture-recognition-on-esp32) · [All projects](../../README.md) · [Next: 04 Matrix multiplication in CUDA →](../04-fast-matrix-multiplication-in-cuda)

| You will learn | You need first |
|---|---|
| Post-training quantization (scale, clipping, calibration); entropy (KL) vs min-max calibration; why INT8 speeds up some models more than others; measuring accuracy without data leakage | Step 02 (INT8 on a microcontroller), PyTorch, a free Colab T4 GPU |

**Status:** 🟡 Pipeline complete · T4 results pending (run the [Colab notebook](notebooks/run_on_colab.ipynb), about 15 minutes)

## Problem
INT8 quantization promises 2–4× speed-ups on GPUs with INT8 tensor cores. The real gain depends on the model and the GPU, and the accuracy cost depends on how the INT8 ranges are chosen. Many blog posts report speed on random inputs and never check accuracy. This project measures **both** on one budget GPU (T4, Turing) with real images.

## How it works

### 1. Quantization in one line
A float value x becomes an 8-bit integer q with a scale s:

$$q = \mathrm{clip}\left(\mathrm{round}\left(\frac{x}{s}\right), -128, 127\right), \qquad x \approx s \cdot q$$

**Example:** if a tensor's values lie in [−6, 6], then s = 6 / 127 = 0.0472. The value 1.0 becomes round(1.0 / 0.0472) = 21, which maps back to 21 × 0.0472 = 0.992. The error (0.008) is the quantization noise.

### 2. Choosing the scale: calibration
Weights are known in advance, but activation ranges depend on the input. **Calibration** runs a few hundred representative images through the network and records every activation's distribution.

| Calibrator | Rule | Weakness |
|---|---|---|
| Min-max | s = max\|x\| / 127 | One outlier stretches the range; most values crowd into a few integer levels |
| **Entropy** (TensorRT default, used here) | Try many clipping thresholds T; keep the one where the KL divergence between the float histogram and its INT8 version is smallest | Clips a few outliers on purpose, to give the common values more resolution |

**Why clipping helps:** if 99.9 % of activations are below 4 but one is 20, min-max gives s = 20/127 = 0.157, so every value below 4 gets only 25 levels. Clipping at 4 gives s = 0.031 and 127 levels, and only 0.1 % of values are clipped.

### 3. Why the speed-up differs between models
- **ResNet-18** is mostly dense 3×3 convolutions: high arithmetic intensity (many operations per byte), so INT8 tensor cores help a lot.
- **MobileNetV3** uses depthwise convolutions (one filter per channel): few operations per byte, so it is limited by memory bandwidth. INT8 halves the bytes compared with FP16, but cannot use the tensor-core compute advantage fully. Expect a smaller gain. ([Step 04](../04-fast-matrix-multiplication-in-cuda) explains arithmetic intensity in detail.)

## Method
```
torchvision model (ImageNet weights)
   └─► ONNX (opset 17, dynamic batch)
         ├─► TensorRT FP32
         ├─► TensorRT FP16
         └─► TensorRT INT8  ◄── entropy calibration on 512 Imagenette *train* images
               │
               ▼
   Top-1 on Imagenette *val* (3,925 images) + GPU latency p50/p99 (batch 1) + throughput (batch 32)
```
- **Dataset:** [Imagenette](https://github.com/fastai/imagenette), 10 real ImageNet classes. ImageNet-pretrained models are scored with no fine-tuning by taking the argmax over those 10 classes' logits.
- **No data leakage:** calibration images come from the train split; evaluation images from the val split.
- **Baseline:** the same model in PyTorch FP32.
- **Timing:** CUDA events, 20 warm-up and 200 timed runs, GPU time only (the method from [step 01](../01-measuring-inference-speed)).

## Results (NVIDIA T4)
_Pending: commit `results/t4/results.csv` and `results/t4/accuracy_vs_latency.png` after running the notebook._

| Model | Backend | Precision | Top-1 | p50 latency, batch 1 (ms) | Throughput, batch 32 (img/s) | Engine (MB) |
|---|---|---|---|---|---|---|
| ResNet-18 | PyTorch | FP32 | – | – | – | – |
| ResNet-18 | TensorRT | FP32 | – | – | – | – |
| ResNet-18 | TensorRT | FP16 | – | – | – | – |
| ResNet-18 | TensorRT | INT8 | – | – | – | – |
| MobileNetV3-L | TensorRT | INT8 | – | – | – | – |

## Calibration study (E1–E6)
Does INT8 accuracy depend on how many calibration images are used, and on the calibration algorithm?

| Experiment | Calibration images | Method |
|---|---|---|
| E1 | 64 | Entropy |
| E2 | 256 | Entropy |
| E3 | 512 | Entropy |
| E4 | 1024 | Entropy |
| E5 | 512 | Min-max |
| E6 | 512 | Percentile (99.99 %) |

For every experiment: top-1 (10 Imagenette classes), top-5 (all 1000 ImageNet classes), mean / p50 / p99 latency, throughput, engine size, activation memory, and **how many layers really run in INT8** (read from the TensorRT engine inspector; layers without an INT8 kernel fall back to FP16/FP32). Each experiment calibrates from scratch, with no shared cache.

**Results:** _pending: `results/t4/calibration_study.csv` and `calibration_study.png`._

## The code
| File | What it does |
|---|---|
| [`src/data.py`](src/data.py) | Downloads Imagenette, maps its 10 classes to ImageNet indices, builds loaders |
| [`src/trt_engine.py`](src/trt_engine.py) | Entropy, min-max and percentile calibrators; `build_engine` (FP32/FP16/INT8); `layer_precisions` (INT8 vs fallback layers); `device_memory_mb`; `TrtRunner` (inference + latency) for the TensorRT 10 API |
| [`src/run_benchmark.py`](src/run_benchmark.py) | Runs the whole experiment and writes `results.csv` |
| [`src/run_calibration_study.py`](src/run_calibration_study.py) | Experiments E1–E6 |
| [`src/plot_results.py`](src/plot_results.py) | Accuracy-vs-latency and throughput plots |
| [`src/plot_calibration.py`](src/plot_calibration.py) | Accuracy vs calibration size and algorithm |

## How to run
**Easiest:** open [`notebooks/run_on_kaggle.ipynb`](notebooks/run_on_kaggle.ipynb) on Kaggle (GPU T4, Internet on) and Run All: main benchmark + calibration study, about 30–40 minutes. A Colab version is in [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb).

On your own NVIDIA GPU:
```bash
pip install -r requirements.txt   # TensorRT 10 (TensorRT 11 removed the INT8 calibrator API)
python src/run_benchmark.py --models resnet18 mobilenet_v3_large --out results/t4
python src/plot_results.py results/t4/results.csv results/t4/accuracy_vs_latency.png
```

## Tested environment
| Component | Version |
|---|---|
| GPU | NVIDIA Tesla T4 (Turing, sm_75), 15 GB, Kaggle |
| NVIDIA driver | 580.178.04 |
| CUDA (PyTorch build) | 13.0 |
| PyTorch | 2.11.0+cu130 |
| TensorRT | **10.16.1.11** (`tensorrt-cu13`), pinned |
| Python | 3.13 |

**Why TensorRT 10 is pinned:** TensorRT 11 removed the implicit INT8 calibrator API (`IInt8EntropyCalibrator2`, `IInt8MinMaxCalibrator`); INT8 there needs explicitly quantized (Q/DQ) ONNX models. `pip install tensorrt` now installs 11.x, so [`requirements.txt`](requirements.txt) and the notebooks pin 10.16.1.11. The exact versions of every run are written to `results/t4/environment.txt`.

## Layout
```
src/          data, TensorRT engine builder + calibrator + runner, benchmark, plots
notebooks/    run_on_colab.ipynb
docs/         TensorRT playbook, INT8 PTQ notes, DLA notes (Jetson)
results/      committed measurements
```

## Limitations and next steps
- [ ] Commit T4 results
- [x] Calibration study code: set sizes 64 / 256 / 512 / 1024 and entropy / min-max / percentile (results pending)
- [ ] Per-layer sensitivity: keep the most error-prone layers in FP16
- [ ] Repeat on a Jetson Orin Nano (GPU + DLA)

---
[← 02 Gesture recognition on ESP32](../02-hand-gesture-recognition-on-esp32) · [All projects](../../README.md) · [Next: 04 Matrix multiplication in CUDA →](../04-fast-matrix-multiplication-in-cuda)
