"""PyTorch -> ONNX -> TensorRT FP32 / FP16 / INT8: accuracy and latency on one GPU.

For each model this script:
  1. exports the ImageNet-pretrained torchvision model to ONNX (dynamic batch),
  2. builds FP32, FP16 and INT8 TensorRT engines (INT8 calibrated on Imagenette *train*),
  3. measures accuracy on Imagenette *val* (3,925 images): top-1 over the 10 Imagenette
     classes and top-5 over all 1000 ImageNet classes,
  4. measures GPU latency (mean / p50 / p99) at batch 1 and throughput at batch 32,
  5. records engine size, run-time activation memory and, for INT8, how many layers
     really run in INT8 (the rest fall back to FP16/FP32),
and compares everything to PyTorch FP32 eager mode.

Example:
    python src/run_benchmark.py --models resnet18 mobilenet_v3_large --out results/t4
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from data import download_imagenette, make_loaders
from trt_engine import TrtRunner, build_engine, device_memory_mb, layer_precisions, make_calibrator


def export_onnx(model: torch.nn.Module, path: Path) -> None:
    """Exports a single self-contained .onnx file with a dynamic batch dimension.

    PyTorch >= 2.9 defaults to the dynamo exporter (needs `onnxscript`) and may write the
    weights to a separate .data file; TensorRT is simplest with one file, so we ask the
    classic exporter first and fall back to dynamo with external_data=False.
    """
    x = torch.randn(1, 3, 224, 224)
    kwargs = dict(input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    try:
        torch.onnx.export(model, x, str(path), opset_version=17, dynamo=False, **kwargs)
    except TypeError:  # PyTorch < 2.5 has no `dynamo` argument
        torch.onnx.export(model, x, str(path), opset_version=17, **kwargs)
    except Exception as e:  # classic exporter unavailable: use dynamo
        print(f"# classic ONNX exporter failed ({type(e).__name__}: {e}); using dynamo exporter")
        torch.onnx.export(model, x, str(path), opset_version=18, dynamo=True, external_data=False, **kwargs)


@torch.no_grad()
def accuracy(predict, loader, class_idx: torch.Tensor) -> dict:
    """top1: argmax over the 10 Imagenette classes' logits.
    top5: true ImageNet class among the 5 highest of all 1000 logits (stricter)."""
    correct1 = correct5 = total = 0
    class_idx = class_idx.cuda()
    for x, y in loader:
        logits = predict(x.cuda())
        y = y.cuda()
        correct1 += int((logits[:, class_idx].argmax(dim=1) == y).sum())
        correct5 += int((logits.topk(5, dim=1).indices == class_idx[y][:, None]).any(dim=1).sum())
        total += y.numel()
    return {"top1": correct1 / total, "top5_1000": correct5 / total}


@torch.no_grad()
def torch_latency_ms(model, x, warmup=20, iters=200) -> list[float]:
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        model(x)
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e))
    return times


def summarize(times_b1: list[float], times_b32: list[float]) -> dict:
    return {
        "mean_ms_b1": float(np.mean(times_b1)),
        "p50_ms_b1": float(np.percentile(times_b1, 50)),
        "p99_ms_b1": float(np.percentile(times_b1, 99)),
        "throughput_img_s_b32": 32 * 1000.0 / float(np.median(times_b32)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_large"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/t4")
    ap.add_argument("--n_calib", type=int, default=512, help="calibration images (from train split)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--calibrator", default="entropy", choices=["entropy", "minmax", "percentile"])
    args = ap.parse_args()

    assert torch.cuda.is_available(), "needs an NVIDIA GPU"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = download_imagenette(args.data)
    gpu = torch.cuda.get_device_name()
    rows = []

    for name in args.models:
        print(f"\n=== {name} on {gpu} ===")
        model = torchvision.models.get_model(name, weights="DEFAULT").eval()
        onnx_path = out / f"{name}.onnx"
        export_onnx(model, onnx_path)
        model = model.cuda()

        calib_loader, eval_loader, class_idx = make_loaders(root, args.batch, args.n_calib)
        x1 = torch.randn(1, 3, 224, 224, device="cuda")
        x32 = torch.randn(args.batch, 3, 224, 224, device="cuda")

        # Baseline: PyTorch FP32 eager
        acc = accuracy(model, eval_loader, class_idx)
        rows.append({"model": name, "backend": "pytorch", "precision": "fp32", **acc,
                     "build_s": 0.0, "engine_mb": 0.0, "activation_mem_mb": 0.0,
                     "layers_int8": 0, "layers_fp16": 0, "layers_fp32": 0,
                     **summarize(torch_latency_ms(model, x1), torch_latency_ms(model, x32))})
        print(rows[-1])

        for precision in ["fp32", "fp16", "int8"]:
            calibrator = None
            if precision == "int8":
                calibrator = make_calibrator(args.calibrator, (x for x, _ in calib_loader), args.batch,
                                             out / f"{name}_int8_{args.calibrator}.cache")
            t0 = time.time()
            engine = build_engine(onnx_path, precision, max_batch=args.batch, calibrator=calibrator)
            build_s = time.time() - t0

            runner = TrtRunner(engine)
            acc = accuracy(runner, eval_loader, class_idx)
            prec = layer_precisions(engine)
            (out / f"{name}_{precision}_layers.json").write_text(__import__("json").dumps(prec, indent=1))
            rows.append({"model": name, "backend": "tensorrt", "precision": precision, **acc,
                         "build_s": build_s, "engine_mb": len(engine) / 1e6,
                         "activation_mem_mb": device_memory_mb(engine),
                         "layers_int8": prec["int8"], "layers_fp16": prec["fp16"], "layers_fp32": prec["fp32"],
                         **summarize(runner.latency_ms(x1), runner.latency_ms(x32))})
            print(rows[-1])

    csv_path = out / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    (out / "environment.txt").write_text(
        f"gpu={gpu}\ntorch={torch.__version__}\ntorchvision={torchvision.__version__}\n"
        f"tensorrt={__import__('tensorrt').__version__}\ncuda={torch.version.cuda}\n")
    print(f"\nSaved {csv_path}")


if __name__ == "__main__":
    main()
