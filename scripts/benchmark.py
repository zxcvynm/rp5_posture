"""Measure inference speed of ONNX pose models on this machine (run it on the Pi).

    python -m scripts.benchmark models/yolo11n-pose_320_fp32.onnx \
        models/yolo11n-pose_320_int8.onnx --threads 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from posture.yolo_pose import YoloPoseOnnx, decode, preprocess


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--image", type=Path, help="real image for the full pipeline (default: gray frame)")
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--threads", type=int, default=4, help="the Pi 5 has 4 cores")
    args = p.parse_args()

    frame = cv2.imread(str(args.image)) if args.image else np.full((480, 640, 3), 114, np.uint8)
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")

    print(f"{'model':40s} {'infer ms':>9s} {'p90 ms':>7s} {'total ms':>9s} {'FPS':>6s}")
    for path in args.models:
        model = YoloPoseOnnx(path, threads=args.threads)
        tensor, info = preprocess(frame, model.imgsz)
        for _ in range(args.warmup):
            model.infer_raw(tensor)
        infer, total = [], []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            tensor, info = preprocess(frame, model.imgsz)
            t1 = time.perf_counter()
            out = model.infer_raw(tensor)
            t2 = time.perf_counter()
            decode(out, info)
            t3 = time.perf_counter()
            infer.append(t2 - t1)
            total.append(t3 - t0)
        med = float(np.median(total)) * 1000
        print(f"{path.name:40s} {np.median(infer) * 1000:9.1f} "
              f"{np.percentile(infer, 90) * 1000:7.1f} {med:9.1f} {1000 / med:6.1f}")


if __name__ == "__main__":
    main()
