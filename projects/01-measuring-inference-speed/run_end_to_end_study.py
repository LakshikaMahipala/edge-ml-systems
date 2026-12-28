"""End-to-end CPU inference study: where does the time go, and does C++ preprocessing help?

One request = decode JPEG -> preprocess -> ResNet-18 inference -> postprocess (softmax + top-5).
The script times every stage separately for three preprocessing paths that produce the
same NCHW float32 tensor from the same JPEG file:

  pil     PIL decode + torchvision transforms (the usual Python baseline)
  opencv  OpenCV-Python decode + NumPy normalisation
  cpp     OpenCV C++ decode + AVX2 normalisation via a pybind11 extension (cpp_preproc/)

All three resize straight to 224x224 (bilinear) and normalise with ImageNet mean/std.
Percentiles use NumPy's default linear interpolation.

Outputs (in --out):
  stage_latency.csv   path, stage, n, mean, p50, p90, p99 (ms)
  summary.csv         one row per path: stage shares of end-to-end time, speed-ups
  tensor_check.csv    max |difference| between the paths' tensors
  breakdown.png       stacked bars: preprocess / inference / postprocess per path
  environment.json    CPU, threads, library versions

Example:
  python run_end_to_end_study.py --out results/e2e --threads 4
  python run_end_to_end_study.py --skip_model      # preprocessing only (no PyTorch needed)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SIZE = 224


def make_test_image(path: Path, seed: int = 0) -> None:
    """A deterministic 640x480 photo-like JPEG (smooth noise), so runs are repeatable."""
    import cv2
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def make_preprocessors(image: str) -> dict:
    """name -> callable returning a (1, 3, 224, 224) float32 NumPy array."""
    import cv2
    paths = {}

    def opencv_path():
        rgb = cv2.cvtColor(cv2.imread(image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        x = (x * (1.0 / 255.0) - MEAN) / STD
        return np.ascontiguousarray(x.transpose(2, 0, 1))[None]

    try:
        from PIL import Image
        from torchvision import transforms

        tf = transforms.Compose([
            transforms.Resize((SIZE, SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN.tolist(), STD.tolist()),
        ])

        def pil_path():
            with Image.open(image) as im:
                return tf(im.convert("RGB")).unsqueeze(0).numpy()

        paths["pil"] = pil_path
    except ImportError:
        print("# torchvision not installed: skipping the PIL path")

    paths["opencv"] = opencv_path

    try:
        import cpp_preproc_ext  # built from cpp_preproc/ (see README)

        paths["cpp"] = lambda: cpp_preproc_ext.load_resize_normalize(image, SIZE, SIZE)
    except ImportError:
        print("# cpp_preproc_ext not importable: skipping the C++ path")
    return paths


def percentiles(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "mean": a.mean(), "p50": np.percentile(a, 50),
            "p90": np.percentile(a, 90), "p99": np.percentile(a, 99)}


def run_path(pre, model, warmup: int, iters: int) -> dict:
    """Times each stage of `iters` sequential requests. Returns stage -> list of ms."""
    torch = sys.modules.get("torch")
    stages = {"preprocess": [], "inference": [], "postprocess": [], "end_to_end": []}
    for i in range(warmup + iters):
        t0 = time.perf_counter_ns()
        x = pre()
        t1 = time.perf_counter_ns()
        if model is not None:
            with torch.inference_mode():
                logits = model(torch.from_numpy(x))
            t2 = time.perf_counter_ns()
            top5 = torch.softmax(logits, dim=1).topk(5)
            _ = (top5.values.tolist(), top5.indices.tolist())
        else:
            t2 = time.perf_counter_ns()
        t3 = time.perf_counter_ns()
        if i >= warmup:
            stages["preprocess"].append((t1 - t0) / 1e6)
            if model is not None:
                stages["inference"].append((t2 - t1) / 1e6)
                stages["postprocess"].append((t3 - t2) / 1e6)
            stages["end_to_end"].append((t3 - t0) / 1e6)
    return {k: v for k, v in stages.items() if v}


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def plot(summary: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["path"] for r in summary]
    pre = np.array([r["preprocess_p50_ms"] for r in summary])
    inf = np.array([r.get("inference_p50_ms", 0.0) for r in summary])
    post = np.array([r.get("postprocess_p50_ms", 0.0) for r in summary])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(names, pre, label="preprocess (incl. JPEG decode)", color="#d85a30")
    ax.barh(names, inf, left=pre, label="inference", color="#534ab7")
    ax.barh(names, post, left=pre + inf, label="postprocess", color="#1d9e75")
    for i, total in enumerate(pre + inf + post):
        ax.text(total, i, f" {total:.1f} ms", va="center", fontsize=9)
    ax.set_xlabel("median latency per request (ms)")
    ax.set_title("Where the time goes: one image, ResNet-18 on CPU")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, (pre + inf + post).max() * 1.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="", help="JPEG to use; default: a generated 640x480 test image")
    ap.add_argument("--model", default="resnet18")
    ap.add_argument("--weights", default="DEFAULT", help="'DEFAULT' or 'none' (latency does not depend on weights)")
    ap.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0 = PyTorch default)")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--skip_model", action="store_true", help="measure preprocessing only")
    ap.add_argument("--out", default="results/e2e")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    image = args.image
    if not image:
        image = str(out / "test_image_640x480.jpg")
        make_test_image(Path(image))

    model = None
    env = {"cpu": cpu_name(), "logical_cpus": os.cpu_count(), "python": sys.version.split()[0],
           "platform": platform.platform(), "numpy": np.__version__}
    import cv2
    env["opencv"] = cv2.__version__
    if not args.skip_model:
        import torch
        import torchvision
        if args.threads:
            torch.set_num_threads(args.threads)
        weights = None if args.weights.lower() == "none" else args.weights
        try:
            model = torchvision.models.get_model(args.model, weights=weights).eval()
        except Exception as e:  # no internet: weights only change accuracy, not latency
            print(f"# could not load weights ({e}); using random weights")
            model = torchvision.models.get_model(args.model, weights=None).eval()
            weights = None
        env.update(torch=torch.__version__, torchvision=torchvision.__version__,
                   torch_threads=torch.get_num_threads(), model=args.model, weights=str(weights))

    pre_paths = make_preprocessors(image)
    try:
        import cpp_preproc_ext  # noqa: F401
        env["cpp_extension"] = "loaded"
    except ImportError:
        env["cpp_extension"] = "not available"

    # Correctness first: all paths should produce (almost) the same tensor
    ref = pre_paths["opencv"]()
    checks = []
    for name, fn in pre_paths.items():
        x = fn()
        checks.append({"path": name, "shape": "x".join(map(str, x.shape)), "dtype": str(x.dtype),
                       "max_abs_diff_vs_opencv": float(np.abs(x - ref).max())})
        print(f"# tensor check {name}: {checks[-1]}")

    stage_rows, summary = [], []
    for name, fn in pre_paths.items():
        print(f"# timing path '{name}' ({args.warmup} warm-up + {args.iters} timed requests)")
        stages = run_path(fn, model, args.warmup, args.iters)
        row = {"path": name}
        for stage, ms in stages.items():
            p = percentiles(ms)
            stage_rows.append({"path": name, "stage": stage, **p})
            row[f"{stage}_p50_ms"] = p["p50"]
            row[f"{stage}_p99_ms"] = p["p99"]
        total = sum(row.get(f"{s}_p50_ms", 0.0) for s in ("preprocess", "inference", "postprocess"))
        for s in ("preprocess", "inference", "postprocess"):
            if f"{s}_p50_ms" in row:
                row[f"{s}_share_pct"] = 100.0 * row[f"{s}_p50_ms"] / total
        summary.append(row)

    base = next((r for r in summary if r["path"] == "pil"), summary[0])
    for r in summary:
        r["preprocess_speedup_vs_" + base["path"]] = base["preprocess_p50_ms"] / r["preprocess_p50_ms"]
        r["end_to_end_speedup_vs_" + base["path"]] = base["end_to_end_p50_ms"] / r["end_to_end_p50_ms"]

    def write_csv(path: Path, rows: list[dict]) -> None:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    write_csv(out / "stage_latency.csv", stage_rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "tensor_check.csv", checks)
    env.update(image=Path(image).name, warmup=args.warmup, iters=args.iters,
               percentile_method="numpy linear interpolation")
    (out / "environment.json").write_text(json.dumps(env, indent=2))
    if model is not None:
        plot(summary, out / "breakdown.png")

    print("\npath     pre p50   e2e p50   e2e p99   pre share   pre speed-up")
    for r in summary:
        print(f"{r['path']:<8} {r['preprocess_p50_ms']:7.2f}   {r['end_to_end_p50_ms']:7.2f}   "
              f"{r['end_to_end_p99_ms']:7.2f}   {r.get('preprocess_share_pct', 100):6.1f} %   "
              f"{r['preprocess_speedup_vs_' + base['path']]:5.2f}x")
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
