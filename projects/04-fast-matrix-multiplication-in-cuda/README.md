# 04 · Fast matrix multiplication in CUDA

*CUDA SGEMM optimization: from naive to register blocking*

> Three FP32 matrix-multiplication kernels written by hand in CUDA, each checked against cuBLAS, to show *why* each optimization makes GEMM faster.

**Learning path: step 4 of 7** · [← 03 GPU INT8 with TensorRT](../03-gpu-int8-quantization-with-tensorrt) · [All projects](../../README.md) · [Next: 05 INT8 hardware on FPGA →](../05-int8-neural-network-hardware-fpga)

| You will learn | You need first |
|---|---|
| What TensorRT and cuBLAS do under the hood: the GPU memory hierarchy (global → shared → registers), arithmetic intensity, the roofline model, tiling and register blocking | Step 03, C++, basic CUDA (threads, blocks) |

**Status:** 🟡 Code complete; kernel index maths checked against NumPy in emulation · GPU results pending (run the [Colab notebook](notebooks/run_on_colab.ipynb) on a free T4)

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
_Pending: run `notebooks/run_on_colab.ipynb` and commit `results/gemm_t4.csv` and `results/gemm_t4.png`._

| Size | naive | smem_tiled_32 | register_blocked | cuBLAS |
|---|---|---|---|---|
| 1024 | – | – | – | – |
| 4096 | – | – | – | – |

Every result is checked against cuBLAS before its time is reported: a kernel passes when max |C − C_cuBLAS| / max |C_cuBLAS| < 1e-4.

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

## Layout
```
src/         kernels, benchmark, bandwidth test, helpers
scripts/     plotting
notebooks/   run_on_colab.ipynb
docs/        Nsight profiling notes
results/     committed CSVs and plots
```

## Limitations and next steps
- [ ] Commit T4 results and the roofline plot (code ready: `scripts/plot_roofline.py`)
- [ ] Vectorized `float4` loads and a transposed A tile (avoids shared-memory bank conflicts)
- [ ] Double buffering (load the next tile while computing the current one)
- [ ] Tensor-core versions: FP16 WMMA and INT8

---
[← 03 GPU INT8 with TensorRT](../03-gpu-int8-quantization-with-tensorrt) · [All projects](../../README.md) · [Next: 05 INT8 hardware on FPGA →](../05-int8-neural-network-hardware-fpga)
