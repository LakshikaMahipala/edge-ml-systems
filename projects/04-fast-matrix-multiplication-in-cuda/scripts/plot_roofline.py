"""Roofline plot for the SGEMM kernels.

Usage:
    python scripts/plot_roofline.py results/gemm.csv results/vector_add.csv results/gpu.txt results/roofline.png

Inputs
  gemm.csv        output of gemm_bench
  vector_add.csv  output of vector_add (measured DRAM bandwidth = the slanted roof)
  gpu.txt         "# GPU: <name> | SM <major.minor> | <n> SMs | ..." line from gemm_bench,
                  plus "max_sm_clock_mhz=<value>" from nvidia-smi
Peak FP32 = SMs x FP32 cores per SM x 2 FLOP (FMA) x max SM clock.

Arithmetic intensity (AI) of each kernel is the *analytical* DRAM traffic model, assuming no
cache reuse beyond what the kernel itself does (see README):
  naive               every FMA loads one A and one B value     AI = 2 / 8          = 0.25
  smem_tiled_32       each loaded value is reused 32 times       AI = 32 / 4         = 8
  register_blocked    each block loads (BM + BN) values per k    AI = 2 / (4 (1/BM + 1/BN)) = 16 for 64x64
The measured GFLOP/s of the largest matrix size is placed at that AI. cuBLAS is drawn as a
horizontal line because its tiling is not public.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FP32_CORES_PER_SM = {(6, 0): 64, (6, 1): 128, (7, 0): 64, (7, 5): 64, (8, 0): 64,
                     (8, 6): 128, (8, 9): 128, (9, 0): 128}
ANALYTIC_AI = {"naive": 0.25, "smem_tiled_32": 8.0, "register_blocked_64x64": 16.0}


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit("usage: plot_roofline.py <gemm.csv> <vector_add.csv> <gpu.txt> <out.png>")
    gemm = pd.read_csv(sys.argv[1], comment="#")
    bw = float(pd.read_csv(sys.argv[2], comment="#")["bandwidth_GBps"].iloc[0])
    info = Path(sys.argv[3]).read_text()
    m = re.search(r"GPU: (.+?) \| SM (\d+)\.(\d+) \| (\d+) SMs", info)
    clock = float(re.search(r"max_sm_clock_mhz=(\d+)", info).group(1))
    name, cc, sms = m.group(1), (int(m.group(2)), int(m.group(3))), int(m.group(4))
    peak = sms * FP32_CORES_PER_SM.get(cc, 64) * 2 * clock / 1e3  # GFLOP/s
    ridge = peak / bw

    n = gemm["M"].max()
    big = gemm[gemm["M"] == n].set_index("kernel")
    ai = np.logspace(-1.5, 2.5, 300)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog(ai, np.minimum(peak, ai * bw), color="#333", lw=2)
    ax.axvline(ridge, ls=":", color="#888")
    ax.text(ridge * 1.08, peak * 0.012, f"ridge {ridge:.1f} FLOP/B", fontsize=8, color="#555")
    ax.text(0.04, 0.04 * bw * 1.3, f"DRAM {bw:.0f} GB/s (measured)", fontsize=8, rotation=33, color="#555")
    ax.text(ai[-1], peak * 1.1, f"peak FP32 {peak / 1e3:.2f} TFLOP/s", fontsize=8, ha="right", color="#555")
    colors = {"naive": "#d85a30", "smem_tiled_32": "#ba7517", "register_blocked_64x64": "#534ab7"}
    for k, a in ANALYTIC_AI.items():
        if k in big.index:
            g = big.loc[k, "gflops"]
            ax.plot(a, g, "o", ms=8, color=colors[k])
            pct = 100 * g / min(peak, a * bw)
            note = "above the no-cache roof: L1/L2 caches add reuse" if pct > 100 else f"{pct:.0f}% of roof"
            ax.annotate(f"{k}\n{g:.0f} GFLOP/s ({note})",
                        (a, g), xytext=(6, -14), textcoords="offset points", fontsize=7.5, color=colors[k])
    if "cublas" in big.index:
        c = big.loc["cublas", "gflops"]
        ax.axhline(c, ls="--", color="#1d9e75")
        ax.text(0.04, c * 1.08, f"cuBLAS {c:.0f} GFLOP/s", fontsize=8, color="#1d9e75")
    ax.set(xlabel="arithmetic intensity (FLOP / byte of DRAM traffic)", ylabel="GFLOP/s",
           title=f"SGEMM roofline, {name}, M = N = K = {n}")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    out = Path(sys.argv[4])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"peak={peak:.0f} GFLOP/s, bandwidth={bw:.0f} GB/s, ridge={ridge:.1f} FLOP/B; saved {out}")


if __name__ == "__main__":
    main()
