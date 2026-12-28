"""Plot the INT8 calibration study.

Usage:
    python src/plot_calibration.py results/t4/calibration_study.csv results/t4/results.csv results/t4/calibration_study.png

Left: top-1 accuracy vs number of calibration images (entropy), with the FP32 TensorRT
accuracy as a dashed line. Right: top-1 accuracy of entropy / min-max / percentile at 512 images.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("usage: plot_calibration.py <calibration_study.csv> <results.csv> <out.png>")
    cal = pd.read_csv(sys.argv[1])
    cal = cal[cal["status"] == "ok"]
    base = pd.read_csv(sys.argv[2])
    fp32 = base[(base["backend"] == "tensorrt") & (base["precision"] == "fp32")].set_index("model")["top1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {}
    for model, g in cal.groupby("model"):
        ent = g[g["method"] == "entropy"].sort_values("calib_images")
        line, = ax1.plot(ent["calib_images"], 100 * ent["top1"], marker="o", label=f"{model} INT8")
        colors[model] = line.get_color()
        if model in fp32:
            ax1.axhline(100 * fp32[model], ls="--", color=line.get_color(), alpha=0.6, label=f"{model} FP32")
    ax1.set(xscale="log", xlabel="calibration images (entropy)", ylabel="top-1 accuracy (%)",
            title="Does more calibration data help?")
    ax1.set_xticks(sorted(cal["calib_images"].unique()))
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())

    at512 = cal[cal["calib_images"] == 512]
    methods = ["entropy", "minmax", "percentile"]
    models = sorted(at512["model"].unique())
    width = 0.8 / max(len(models), 1)
    for i, model in enumerate(models):
        g = at512[at512["model"] == model].set_index("method")
        vals = [100 * g["top1"].get(m, float("nan")) for m in methods]
        xs = [j + i * width for j in range(len(methods))]
        ax2.bar(xs, vals, width=width, label=model, color=colors.get(model))
        for x, v in zip(xs, vals):
            if v == v:
                ax2.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks([j + width * (len(models) - 1) / 2 for j in range(len(methods))], methods)
    lo = 100 * cal["top1"].min()
    ax2.set(ylabel="top-1 accuracy (%)", title="Calibration algorithm (512 images)", ylim=(max(0, lo - 5), 100))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path(sys.argv[3])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
