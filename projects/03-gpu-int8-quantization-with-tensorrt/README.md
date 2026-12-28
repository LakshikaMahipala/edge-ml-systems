# 03 · GPU INT8 quantization with TensorRT

*TensorRT FP32 / FP16 / INT8: accuracy vs speed on an affordable GPU*

> How much faster does INT8 TensorRT make a CNN on an NVIDIA T4, and how much accuracy does it cost? Measured end to end, from a PyTorch model to a calibrated INT8 engine, on a real labelled dataset.

**Learning path: step 3 of 7** · [← 02 Gesture recognition on ESP32](../02-hand-gesture-recognition-on-esp32) · [All projects](../../README.md) · [Next: 04 Matrix multiplication in CUDA →](../04-fast-matrix-multiplication-in-cuda)

| You will learn | You need first |
|---|---|
| Post-training quantization (scale, clipping, calibration); entropy (KL) vs min-max calibration; why INT8 speeds up some models more than others; measuring accuracy without data leakage | Step 02 (INT8 on a microcontroller), PyTorch, a free Colab T4 GPU |

**Status:** ✅ Measured on an NVIDIA T4 (Kaggle) · main benchmark + calibration study (12 INT8 engines)

## Key result
INT8 ResNet-18 runs at **11,767 images/s** (batch 32), **9.9× TensorRT FP32** and **11.1× PyTorch**, with top-1 unchanged (99.01 % vs 99.03 %). But calibration matters: **MobileNetV3-Large collapses to 18.8 % top-1 with 64 calibration images and to 24.2 % with min-max calibration**, while entropy (≥ 256 images) and percentile calibration keep it at 99.3 %.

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
Kaggle, Tesla T4, TensorRT 10.16.1.11, PyTorch 2.11 + CUDA 13.0. Top-1 over the 10 Imagenette classes, top-5 over all 1000 ImageNet classes, 3,925 validation images. Raw data: [`results/t4/results.csv`](results/t4/results.csv); the executed notebook with every output: [`results/t4/run_on_kaggle_executed.ipynb`](results/t4/run_on_kaggle_executed.ipynb).

| Model | Backend | Precision | Top-1 | Top-5 | Throughput, batch 32 (img/s) | p50 latency, batch 1 (ms) | Engine (MB) | Layers in INT8 |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 | PyTorch | FP32 | 99.03 % | 95.01 % | 1,061 | 3.10 | – | – |
| ResNet-18 | TensorRT | FP32 | 99.03 % | 95.01 % | 1,184 | 2.39 | 54.2 | 0 / 28 |
| ResNet-18 | TensorRT | FP16 | 99.03 % | 94.93 % | 5,333 | 1.65 | 23.6 | 0 / 25 |
| ResNet-18 | TensorRT | **INT8** | 99.01 % | 94.85 % | **11,767** | 0.92 | **12.0** | 23 / 25 |
| MobileNetV3-L | PyTorch | FP32 | 99.54 % | 96.74 % | 1,407 | 6.42 | – | – |
| MobileNetV3-L | TensorRT | FP32 | 99.54 % | 96.74 % | 2,461 | 1.98 | 22.6 | 0 / 138 |
| MobileNetV3-L | TensorRT | FP16 | 99.57 % | 96.74 % | 6,068 | 1.66 | 12.0 | 0 / 100 |
| MobileNetV3-L | TensorRT | **INT8** | 99.31 % | 95.11 % | **9,634** | 1.10 | **8.8** | 91 / 99 |

![Accuracy vs latency](results/t4/accuracy_vs_latency.png)

**What the numbers show**
1. **INT8 helps ResNet-18 more than MobileNetV3.** INT8 over FP16: ResNet-18 2.2× (5,333 → 11,767 img/s), MobileNetV3 only 1.6× (6,068 → 9,634). MobileNet's depthwise convolutions have low arithmetic intensity, so they are memory-bound and gain less from faster INT8 maths (the roofline argument from [step 04](../04-fast-matrix-multiplication-in-cuda)).
2. **Accuracy cost is small with good calibration:** −0.02 points (ResNet-18) and −0.23 points (MobileNetV3) top-1.
3. **"INT8" is not all INT8.** The engine inspector shows 23 of 25 ResNet layers and 91 of 99 MobileNet layers in INT8; the rest (first/last layers, some activations) fall back to FP16/FP32.
4. **Model size:** INT8 engines are 4.5× (ResNet) and 2.6× (MobileNet) smaller than FP32.
5. **Batch-1 latency is noisy at this scale** (about 1 ms, dominated by kernel-launch overhead; p50 values move by ±0.4 ms between identical engines in the calibration study). Throughput at batch 32 is the more reliable comparison.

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

**Results** ([`results/t4/calibration_study.csv`](results/t4/calibration_study.csv)):

| Experiment | Images | Method | ResNet-18 top-1 | MobileNetV3-L top-1 |
|---|---|---|---|---|
| E1 | 64 | Entropy | 98.98 % | **18.80 %** |
| E2 | 256 | Entropy | 99.01 % | 99.29 % |
| E3 | 512 | Entropy | 99.01 % | 99.34 % |
| E4 | 1024 | Entropy | 99.03 % | 99.24 % |
| E5 | 512 | Min-max | 98.96 % | **24.20 %** |
| E6 | 512 | Percentile (99.99 %) | 99.01 % | 99.36 % |

![Calibration study](results/t4/calibration_study.png)

**Findings**
- **ResNet-18 is robust:** every experiment stays within 0.07 points of FP32.
- **MobileNetV3 is fragile.** With only 64 images, or with min-max ranges, it collapses (18.8 % and 24.2 %). MobileNetV3 has hard-swish activations and squeeze-and-excitation blocks with a few very large activation outliers. Min-max stretches the INT8 range to cover them, which leaves almost no resolution for the normal values; with 64 images the entropy histograms are too sparse to place the clipping point well.
- **256 images are enough** for entropy calibration here; 1,024 brings no further gain.
- **Percentile (99.99 %) is the best single setting** for MobileNetV3 (99.36 %), because it clips the outliers explicitly.
- **Speed does not depend on calibration:** throughput is the same within noise for all experiments of a model (ResNet ~11,800 img/s, MobileNet ~9,600 img/s), and the number of INT8 layers changes by at most 4.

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
- [x] T4 results and calibration study (E1–E6)
- [ ] Per-layer sensitivity: keep the most error-prone layers in FP16
- [ ] Repeat on a Jetson Orin Nano (GPU + DLA)

---
[← 02 Gesture recognition on ESP32](../02-hand-gesture-recognition-on-esp32) · [All projects](../../README.md) · [Next: 04 Matrix multiplication in CUDA →](../04-fast-matrix-multiplication-in-cuda)
