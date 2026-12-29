"""Random test vectors for tb_bnn_dot and tb_bnn_layer.

    python gen_vectors.py --word_w 64 --out ../vectors
"""
import argparse
from pathlib import Path

import numpy as np

from bnn_ref import binary_layer, dot_words

N_BITS = 256
N_NEURONS = 16


def rand_words(rng, shape, word_w):
    """Random unsigned integers of word_w bits (Python ints, any width)."""
    parts = rng.integers(0, 2**32, size=(*shape, word_w // 32), dtype=np.uint64)
    out = np.empty(shape, dtype=object)
    for idx in np.ndindex(*shape):
        out[idx] = sum(int(p) << (32 * j) for j, p in enumerate(parts[idx]))
    return out


def hexw(v, word_w):
    return f"{int(v) & ((1 << word_w) - 1):0{word_w // 4}x}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", type=int, default=500)
    ap.add_argument("--layer_tests", type=int, default=100)
    ap.add_argument("--word_w", type=int, default=32, choices=[32, 64, 128])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="vectors")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ww, n_words = args.word_w, N_BITS // args.word_w
    full = (1 << ww) - 1

    # dot-product core
    a = rand_words(rng, (args.tests, n_words), ww)
    w = rand_words(rng, (args.tests, n_words), ww)
    a[0, :], w[0, :] = full, full            # all agree    -> +256
    a[1, :], w[1, :] = full, 0               # all disagree -> -256
    acc = [dot_words(list(ra), list(rw), ww) for ra, rw in zip(a, w)]
    (out / "bnn_a.hex").write_text("".join(hexw(v, ww) for v in a.ravel()))
    (out / "bnn_w.hex").write_text("".join(hexw(v, ww) for v in w.ravel()))
    (out / "bnn_acc.hex").write_text("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in acc))

    # binary layer: N_NEURONS neurons, thresholds around 0 so both outputs occur
    la = rand_words(rng, (args.layer_tests, n_words), ww)
    lw = rand_words(rng, (N_NEURONS, n_words), ww)
    th = rng.integers(-40, 41, size=N_NEURONS)
    dots_all, bits_all = [], []
    for t in range(args.layer_tests):
        d, b = binary_layer(list(la[t]), [list(lw[j]) for j in range(N_NEURONS)], list(th), ww)
        dots_all += d
        bits_all.append(b)
    (out / "layer_a.hex").write_text("".join(hexw(v, ww) for v in la.ravel()))
    # weights: one line per word index, all neurons concatenated (neuron j at bits [ww*j +: ww])
    (out / "layer_w.hex").write_text("".join(
        hexw(sum(int(lw[j, k]) << (ww * j) for j in range(N_NEURONS)), ww * N_NEURONS) for k in range(n_words)))
    (out / "layer_thresh.hex").write_text("".join(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in th))
    (out / "layer_dots.hex").write_text("".join(f"{v & 0xFFFFFFFF:08x}\n" for v in dots_all))
    (out / "layer_bits.hex").write_text("".join(f"{b:04x}\n" for b in bits_all))
    ones = np.mean([bin(b).count("1") / N_NEURONS for b in bits_all])

    (out / "config.svh").write_text(
        f"`define N_TESTS {args.tests}\n`define N_LAYER_TESTS {args.layer_tests}\n"
        f"`define N_BITS {N_BITS}\n`define WORD_W {ww}\n`define N_NEURONS {N_NEURONS}\n")
    print(f"wrote BNN vectors to {out}/ (WORD_W={ww}; layer outputs that are +1: {100 * ones:.0f}%)")


if __name__ == "__main__":
    main()
