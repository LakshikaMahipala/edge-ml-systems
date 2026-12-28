"""How much accuracy does a power-of-two output scale cost compared with TFLite-style M0 * 2^-n?

For many random fully-connected layers (float weights, ReLU-like inputs) this script
  1. quantizes inputs and weights to int8 (symmetric, per tensor) and computes the int32
     accumulator exactly as the RTL does,
  2. requantizes the accumulator to int8 in two ways
       pot : y = acc >> shift, with the smallest shift that avoids saturation (this project)
       m0  : y = acc * M0 * 2^-31 * 2^-n, with the output scale set exactly to absmax / 127
  3. compares both with the float layer output (signal-to-quantization-noise ratio, SQNR).

The input/weight quantization error is the same for both paths, so any difference comes
from the requantization alone.

    python requant_study.py --layers 500 --out ../results/requant_study
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from int8_ref import quantize_multiplier, quantize_symmetric, requant_int8, requant_int8_m0


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    noise = np.mean((ref - approx) ** 2)
    return float(10 * np.log10(np.mean(ref ** 2) / noise)) if noise > 0 else float("inf")


def one_layer(rng, n_in: int, n_out: int, batch: int) -> dict:
    w_f = rng.normal(0, 1 / np.sqrt(n_in), size=(n_out, n_in)) * rng.uniform(0.2, 3.0)
    b_f = rng.normal(0, 0.1, size=n_out)
    x_f = np.maximum(rng.normal(0, 1, size=(batch, n_in)), 0) * rng.uniform(0.2, 5.0)
    y_f = x_f @ w_f.T + b_f

    x_q, s_x = quantize_symmetric(x_f)
    w_q, s_w = quantize_symmetric(w_f)
    s_acc = s_x * s_w
    acc = x_q.astype(np.int64) @ w_q.astype(np.int64).T + np.round(b_f / s_acc).astype(np.int64)
    y_absmax = float(np.abs(y_f).max())

    # pot: output scale s_acc * 2^shift, smallest shift with no saturation
    shift = max(0, int(np.ceil(np.log2(y_absmax / (127 * s_acc)))))
    y_pot = requant_int8(acc, shift).astype(np.float64) * s_acc * 2.0**shift

    # m0: output scale exactly y_absmax / 127
    s_y = y_absmax / 127
    m0, n = quantize_multiplier(s_acc / s_y)
    y_m0 = requant_int8_m0(acc, m0, n).astype(np.float64) * s_y

    # float reference with the same int8 inputs/weights: isolates the requantization error
    y_acc = acc.astype(np.float64) * s_acc
    return {
        "scale_ratio_pot_vs_ideal": s_acc * 2.0**shift / s_y,       # 1.0 = perfect; up to 2.0
        "sqnr_pot_db": sqnr_db(y_f, y_pot),
        "sqnr_m0_db": sqnr_db(y_f, y_m0),
        "requant_sqnr_pot_db": sqnr_db(y_acc, y_pot),
        "requant_sqnr_m0_db": sqnr_db(y_acc, y_m0),
        "int8_range_used_pot": float(np.abs(y_pot / (s_acc * 2.0**shift)).max() / 127),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=500)
    ap.add_argument("--in_features", type=int, default=64)
    ap.add_argument("--out_features", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="../results/requant_study")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = [one_layer(rng, args.in_features, args.out_features, args.batch) for _ in range(args.layers)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "requant_study.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.4f}" for k, v in r.items()})

    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    gain = a["sqnr_m0_db"] - a["sqnr_pot_db"]
    summary = {
        "layers": args.layers,
        "median_sqnr_pot_db": float(np.median(a["sqnr_pot_db"])),
        "median_sqnr_m0_db": float(np.median(a["sqnr_m0_db"])),
        "median_gain_db": float(np.median(gain)),
        "max_gain_db": float(gain.max()),
        "layers_where_m0_better_pct": float(100 * np.mean(gain > 0)),
        "median_requant_sqnr_pot_db": float(np.median(a["requant_sqnr_pot_db"])),
        "median_requant_sqnr_m0_db": float(np.median(a["requant_sqnr_m0_db"])),
        "median_int8_range_used_pot_pct": float(100 * np.median(a["int8_range_used_pot"])),
    }
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        for k, v in summary.items():
            w.writerow([k, f"{v:.3f}" if isinstance(v, float) else v])
    for k, v in summary.items():
        print(f"{k:34s} {v:.2f}" if isinstance(v, float) else f"{k:34s} {v}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    ax1.scatter(a["scale_ratio_pot_vs_ideal"], gain, s=6, alpha=0.5, color="#534ab7")
    ax1.set(xlabel="power-of-two output scale / ideal scale", ylabel="SQNR gain of M0 (dB)",
            title="The coarser the power-of-two scale, the more M0 gains")
    ax1.grid(alpha=0.3)
    bins = np.linspace(min(a["sqnr_pot_db"].min(), a["sqnr_m0_db"].min()), max(a["sqnr_pot_db"].max(), a["sqnr_m0_db"].max()), 40)
    ax2.hist(a["sqnr_pot_db"], bins=bins, alpha=0.6, label="power-of-two shift", color="#d85a30")
    ax2.hist(a["sqnr_m0_db"], bins=bins, alpha=0.6, label="M0 x 2^-n (TFLite-style)", color="#1d9e75")
    ax2.set(xlabel="SQNR vs float layer output (dB)", ylabel="layers", title=f"{args.layers} random FC layers")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "requant_study.png", dpi=150)


if __name__ == "__main__":
    main()
