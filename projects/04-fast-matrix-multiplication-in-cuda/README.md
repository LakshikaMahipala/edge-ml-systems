# 04 · Fast matrix multiplication in CUDA

*CUDA SGEMM optimization: from naive to register blocking*

> Three FP32 matrix-multiplication kernels written by hand in CUDA, each checked against cuBLAS, to show *why* each optimization makes GEMM faster.

**Learning path: step 4 of 7** · [← 03 GPU INT8 with TensorRT](../03-gpu-int8-quantization-with-tensorrt) · [All projects](../../README.md) · [Next: 05 INT8 hardware on FPGA →](../05-int8-neural-network-hardware-fpga)

| You will learn | You need first |
|---|---|
| What TensorRT and cuBLAS do under the hood: the GPU memory hierarchy (global → shared → registers), arithmetic intensity, the roofline model, tiling and register blocking | Step 03, C++, basic CUDA (threads, blocks) |

**Status:** ✅ Measured on an NVIDIA T4 (Kaggle, CUDA 13.0) · every kernel matches cuBLAS (normalised error < 1e-4) at every size

## Key result
At 1024 × 1024 the hand-written register-blocked kernel reaches **2,762 GFLOP/s, 99 % of cuBLAS**; at 4096 it holds **2,068 GFLOP/s (51 %)**. The naive kernel stays near **330–450 GFLOP/s** at all sizes, 10–11 % of cuBLAS once matrices are large.

## Problem
Matrix multiplication (GEMM, C = A·B) is most of the compute in neural networks: fully-connected layers, attention (QKᵀ) and convolutions (via im2col) all reduce to it. Multiplying an M×K matrix by a K×N matrix takes 2·M·N·K floating-point operations. Libraries like cuBLAS reach close to the GPU's peak; a straightforward kernel reaches about 1 %. This project closes that gap step by step and explains each step with numbers.

## How it works

### 1. The roofline model
A kernel's speed is limited either by computation or by memory traffic:

$$\text{attainable FLOP/s} = \min(\text{peak FLOP/s},\ \text{AI} \times \text{memory bandwidth})$$

**Arithmetic intensity (AI)** = FLOPs ÷ bytes read from memory. For the T4: peak FP32 ≈ 8.1 TFLOP/s, bandwidth ≈ 320 GB/s, so the "ridge point" is 8.1 × 10¹² / 320 × 10⁹ ≈ **25 FLOP/byte**. Below 25 a kernel is memory-bound; above it, compute-bound. Every optimization below raises AI.

### 2. The three kernels

| # | Kernel | Key idea | Arithmetic intensity | Limited by |
|---|---|---|---|---|
| 1 | `sgemm_naive` | One thread per output element; reads A and B straight from global memory | 0.25 FLOP/byte | DRAM bandwidth (~80 GFLOP/s ceiling, ~1 % of peak) |
| 2 | `sgemm_smem_tiled<32>` | A block loads 32×32 tiles of A and B into shared memory once; each value is reused 32 times | ~8 FLOP/byte from DRAM | Shared-memory bandwidth, `__syncthreads` |
| 3 | `sgemm_register_blocked<64,64,8,4,4>` | Each thread computes a 4×4 output tile kept in registers: 8 shared loads feed 16 FMAs | 4 FLOP per shared load | Approaches the compute limit |
| — | cuBLAS `cublasSgemm` | Vendor-tuned reference | — | — |

**Worked numbers for the naive kernel** (K = 1024, one output element): 2 × 1024 loads × 4 bytes = 8 KB read for 2 × 1024 FLOPs → 0.25 FLOP/byte → 0.25 × 320 GB/s = 80 GFLOP/s at most.

### 3. Register blocking: the outer product
The heart of kernel 3 ([`src/gemm_kernels.cuh`](src/gemm_kernels.cuh)):

```cpp
for (int kk = 0; kk < BK; ++kk) {
    for (int i = 0; i < TM; ++i) reg_a[i] = As[(thread_row * TM + i) * BK + kk];
    for (int j = 0; j < TN; ++j) reg_b[j] = Bs[kk * BN + thread_col * TN + j];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j) acc[i][j] += reg_a[i] * reg_b[j];   // outer product
}
```
A column of 4 values from A and a row of 4 from B produce a 4×4 block of partial sums. The general rule of GPU optimization: move data to a faster, smaller memory once, then reuse it as many times as possible there.

## Results (NVIDIA T4)
Measured on Kaggle: Tesla T4 (40 SMs, max SM clock 1,590 MHz), CUDA 13.0. Raw data: [`results/t4/gemm.csv`](results/t4/gemm.csv), [`vector_add.csv`](results/t4/vector_add.csv), [`gpu.txt`](results/t4/gpu.txt). The executed Kaggle notebook, with every cell output, is in [`results/t4/run_on_kaggle_executed.ipynb`](results/t4/run_on_kaggle_executed.ipynb).

| Size | naive | smem_tiled_32 | register_blocked | cuBLAS | register_blocked as % of cuBLAS |
|---|---|---|---|---|---|
| 256 | 339 | 383 | 359 | 825 | 44 % |
| 512 | 376 | 463 | 1,173 | 2,492 | 47 % |
| 1024 | 325 | 839 | **2,762** | 2,793 | **99 %** |
| 2048 | 450 | 861 | 2,440 | 4,308 | 57 % |
| 4096 | 443 | 842 | 2,068 | 4,030 | 51 % |

All numbers in GFLOP/s, FP32, mean of 20 runs after 5 warm-up runs.

![GEMM throughput](results/t4/gemm.png)

### Roofline
Measured DRAM bandwidth (vector add) is **231 GB/s** (72 % of the 320 GB/s data-sheet value). Peak FP32 = 40 SMs × 64 cores × 2 FLOP × 1.59 GHz = **8.14 TFLOP/s**, so the ridge point is **35.3 FLOP/byte**.

![Roofline](results/t4/roofline.png)

### What the numbers show
1. **Tiling doubles the speed, register blocking doubles it again.** At 4096: naive 443 → tiled 842 (1.9×) → register-blocked 2,068 (2.5×). Each step raises data reuse, as the arithmetic-intensity model predicts (0.25 → 8 → 16 FLOP/byte).
2. **The naive kernel beats its own "no-cache" roof.** With zero reuse it would be limited to 0.25 × 231 = 58 GFLOP/s, but it measures 443. Threads in a warp read the same row of A and neighbouring columns of B, so the L1/L2 caches supply much of the reuse automatically. The analytical model is a lower bound, not a prediction.
3. **The tiled kernel sits at 46 % of its roof.** At AI = 8 the memory roof is 8 × 231 = 1,848 GFLOP/s; it reaches 842. The limit is now shared-memory traffic and `__syncthreads`: each FMA still needs two shared-memory loads.
4. **The register-blocked kernel falls off at large sizes** (99 % of cuBLAS at 1024, 51 % at 4096). cuBLAS keeps improving with size by using larger tiles, vectorised loads and double buffering; this kernel's 64 × 64 tile does not. At 1024 the comparison also flatters it, because cuBLAS itself only reaches 2,793 GFLOP/s there (vs 4,308 at 2048).
5. **Small matrices cannot fill the GPU.** At 256 there are only 16 blocks of 64 × 64 for 40 SMs, so every kernel, cuBLAS included, is far from peak.

Nsight Compute could not measure DRAM traffic on Kaggle (`ERR_NVGPUCTRPERM`: performance counters are blocked), so the roofline uses the analytical intensities.

## The code
| File | What it does |
|---|---|
| [`src/gemm_kernels.cuh`](src/gemm_kernels.cuh) | The three kernels; all handle any M, N, K (edges zero-padded) |
| [`src/gemm_bench.cu`](src/gemm_bench.cu) | Size sweep, cuBLAS check, CSV output |
| [`src/vector_add.cu`](src/vector_add.cu) | Measures real DRAM bandwidth (the roofline's slanted line) |
| [`src/common.cuh`](src/common.cuh) | Error checks, CUDA-event timer, error metric |
| [`scripts/plot_results.py`](scripts/plot_results.py) | GFLOP/s plot |
| [`scripts/plot_roofline.py`](scripts/plot_roofline.py) | Roofline: measured bandwidth + peak FP32, each kernel at its analytical arithmetic intensity |
| [`docs/notes_nsight.md`](docs/notes_nsight.md) | How to profile with Nsight Systems / Compute |

## How to run
**No GPU?** Open [`notebooks/run_on_kaggle.ipynb`](notebooks/run_on_kaggle.ipynb) on Kaggle (GPU T4 or P100, Internet on) and Run All (about 5 minutes). It builds for the detected GPU, runs the bandwidth test and the GEMM sweep, and draws both plots. A Colab version is in [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb).

With the CUDA Toolkit (11.x or 12.x) and CMake ≥ 3.18:
```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75   # 75 = T4, 86 = RTX 30xx, 89 = RTX 40xx
cmake --build build -j
./build/vector_add                                  # bandwidth baseline
./build/gemm_bench 256,512,1024,2048,4096 5 20 | tee results/gemm.csv
python scripts/plot_results.py results/gemm.csv results/gemm.png
```
Output columns: `kernel, M, N, K, time_ms, gflops, pct_of_cublas, max_norm_err, correct`.

**Method:** CUDA events around 20 launches after 5 warm-up launches; host↔device copies excluded; inputs uniform in [−1, 1] with fixed seeds.

## Tested environment
| Component | Version |
|---|---|
| GPU | NVIDIA Tesla T4 (Turing, sm_75), 15 GB, Kaggle |
| NVIDIA driver | 580.178.04 |
| CUDA Toolkit (nvcc) | 13.0.88 |
| CMake | 3.31.10 |
| Host compiler | GCC 13.3.0 |
| Python (plots only) | 3.13, pandas, matplotlib ([`requirements.txt`](requirements.txt)) |

Any CUDA Toolkit ≥ 11.0 and CMake ≥ 3.18 should build it; set `-DCMAKE_CUDA_ARCHITECTURES` for your GPU.

## Layout
```
src/         kernels, benchmark, bandwidth test, helpers
scripts/     plotting
notebooks/   run_on_colab.ipynb
docs/        Nsight profiling notes
results/     committed CSVs and plots
```

## Limitations and next steps
- [x] T4 results and roofline plot
- [ ] Measured DRAM traffic with Nsight Compute on a machine that allows performance counters
- [ ] Vectorized `float4` loads and a transposed A tile (avoids shared-memory bank conflicts)
- [ ] Double buffering (load the next tile while computing the current one)
- [ ] Tensor-core versions: FP16 WMMA and INT8

---
[← 03 GPU INT8 with TensorRT](../03-gpu-int8-quantization-with-tensorrt) · [All projects](../../README.md) · [Next: 05 INT8 hardware on FPGA →](../05-int8-neural-network-hardware-fpga)
