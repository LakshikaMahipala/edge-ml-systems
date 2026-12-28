"""INT8 calibration study: how do calibration set size and algorithm change accuracy and speed?

Experiments (per model):
  E1  64 images,   entropy        E4  1024 images, entropy
  E2  256 images,  entropy        E5  512 images,  min-max
  E3  512 images,  entropy        E6  512 images,  percentile (99.99 %)

Calibration images always come from Imagenette *train*; accuracy is measured on all
3,925 *val* images. Every experiment builds its own engine from scratch (no shared cache).

Outputs (in --out): calibration_study.csv, <model>_<exp>_layers.json, environment.txt

Example:
    python src/run_calibration_study.py --models resnet18 mobilenet_v3_large --out results/t4
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torchvision

from data import download_imagenette, make_loaders
from run_benchmark import accuracy, export_onnx
from trt_engine import CALIBRATORS, TrtRunner, build_engine, device_memory_mb, layer_precisions, make_calibrator

EXPERIMENTS = [
    ("E1", 64, "entropy"),
    ("E2", 256, "entropy"),
    ("E3", 512, "entropy"),
    ("E4", 1024, "entropy"),
    ("E5", 512, "minmax"),
    ("E6", 512, "percentile"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_large"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/t4")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--only", nargs="*", default=None, help="run only these experiment ids, e.g. E1 E5")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs an NVIDIA GPU"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = download_imagenette(args.data)
    gpu = torch.cuda.get_device_name()
    rows = []
    x1 = torch.randn(1, 3, 224, 224, device="cuda")
    x32 = torch.randn(args.batch, 3, 224, 224, device="cuda")

    for name in args.models:
        model = torchvision.models.get_model(name, weights="DEFAULT").eval()
        onnx_path = out / f"{name}.onnx"
        export_onnx(model, onnx_path)
        del model

        for exp, n_calib, method in EXPERIMENTS:
            if args.only and exp not in args.only:
                continue
            print(f"\n=== {name} {exp}: {n_calib} images, {method} ===")
            row = {"model": name, "experiment": exp, "calib_images": n_calib, "method": method}
            if method not in CALIBRATORS:
                row["status"] = "calibrator not available in this TensorRT version"
                rows.append(row)
                print(row["status"])
                continue
            try:
                calib_loader, eval_loader, class_idx = make_loaders(root, args.batch, n_calib)
                cache = out / "calib_cache" / f"{name}_{exp}.cache"
                cache.unlink(missing_ok=True)  # each experiment calibrates from scratch
                calibrator = make_calibrator(method, (x for x, _ in calib_loader), args.batch, cache)
                t0 = time.time()
                engine = build_engine(onnx_path, "int8", max_batch=args.batch, calibrator=calibrator)
                build_s = time.time() - t0
                runner = TrtRunner(engine)
                acc = accuracy(runner, eval_loader, class_idx)
                t1, t32 = runner.latency_ms(x1), runner.latency_ms(x32)
                prec = layer_precisions(engine)
                (out / f"{name}_{exp}_layers.json").write_text(json.dumps(prec, indent=1))
                row.update(status="ok", **acc,
                           mean_ms_b1=float(np.mean(t1)), p50_ms_b1=float(np.percentile(t1, 50)),
                           p99_ms_b1=float(np.percentile(t1, 99)),
                           throughput_img_s_b32=32 * 1000.0 / float(np.median(t32)),
                           engine_mb=len(engine) / 1e6, activation_mem_mb=device_memory_mb(engine),
                           build_s=build_s, layers_int8=prec["int8"], layers_fp16=prec["fp16"],
                           layers_fp32=prec["fp32"])
                del runner, engine
                torch.cuda.empty_cache()
            except Exception as e:  # keep going: one failed experiment should not lose the rest
                traceback.print_exc()
                row["status"] = f"failed: {type(e).__name__}: {e}"[:200]
            rows.append(row)
            print(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "calibration_study.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    (out / "environment.txt").write_text(
        f"gpu={gpu}\ntorch={torch.__version__}\ntorchvision={torchvision.__version__}\n"
        f"tensorrt={__import__('tensorrt').__version__}\ncuda={torch.version.cuda}\n")
    print(f"\nSaved {out / 'calibration_study.csv'}")


if __name__ == "__main__":
    main()
