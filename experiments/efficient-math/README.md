# Efficient maths for DNN kernels

Four studies of algorithms that cut the number of multiplications in convolution and matrix multiply, each with a NumPy implementation, a correctness check against the direct method, a CPU benchmark and a note on what it means for FPGA hardware.

| Study | Idea | Status |
|---|---|---|
| [winograd](winograd) | F(2×2, 3×3): 16 instead of 36 multiplies per 2×2 output tile | ✅ max error 2e-6 vs direct conv |
| [fft_conv](fft_conv) | Convolution as pointwise multiply in the frequency domain; finds the kernel size where FFT wins | ✅ crossover results in `results/` |
| [strassen](strassen) | 7 instead of 8 block multiplies, O(N^2.81) | ✅ results in `results/` |
| [low_rank_svd](low_rank_svd) | Factor a linear layer W ≈ U·V to save parameters and FLOPs | 🟡 needs PyTorch re-run |

Run any study with `python src/benchmark_<name>.py` from its folder.
