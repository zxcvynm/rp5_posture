"""Compare keypoint accuracy (COCO OKS AP) of FP32 and INT8 ONNX models on the CPU.

    python -m quantization.evaluate models/yolo11n-pose_320_fp32.onnx \
        models/yolo11n-pose_320_int8.onnx --coco-dir datasets/coco

The first model is the reference; the table shows how much AP each other model
loses relative to it. Timings here are server CPU numbers and say nothing about
the Pi; use scripts/benchmark.py on the Pi for that.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

from posture.yolo_pose import YoloPoseOnnx  # noqa: E402


def evaluate(model_path: Path, coco: COCO, image_ids, images_dir: Path, args) -> dict:
    model = YoloPoseOnnx(model_path, threads=args.threads)
    results, times = [], []
    for n, img_id in enumerate(image_ids, 1):
        info = coco.loadImgs(img_id)[0]
        image = cv2.imread(str(images_dir / info["file_name"]))
        t0 = time.perf_counter()
        dets = model(image, conf_thres=args.conf, iou_thres=args.iou, max_det=args.max_det)
        times.append(time.perf_counter() - t0)
        for d in dets:
            results.append({"image_id": img_id, "category_id": 1, "score": round(d.score, 5),
                            "keypoints": [round(float(v), 2) for v in d.keypoints.reshape(-1)]})
        if n % 200 == 0:
            print(f"  {model_path.name}: {n}/{len(image_ids)}", flush=True)

    ap = ap50 = 0.0
    if results:
        with contextlib.redirect_stdout(io.StringIO()):
            dt = coco.loadRes(results)
            ev = COCOeval(coco, dt, "keypoints")
            ev.params.imgIds = list(image_ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        ap, ap50 = float(ev.stats[0]), float(ev.stats[1])
    return {"model": model_path.name, "ap": ap, "ap50": ap50,
            "ms_median": float(np.median(times) * 1000), "size_mb": model_path.stat().st_size / 1e6}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--coco-dir", type=Path, default=Path("datasets/coco"))
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N images")
    p.add_argument("--threads", type=int, default=8,
                   help="CPU threads per model; keep it modest on a shared server")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--out", type=Path, help="write the results table as JSON")
    args = p.parse_args()

    with open(args.coco_dir / "splits.json", encoding="utf-8") as f:
        image_ids = json.load(f)["eval"]
    if args.limit:
        image_ids = image_ids[:args.limit]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(args.coco_dir / "annotations" / "person_keypoints_val2017.json"))

    rows = [evaluate(m, coco, image_ids, args.coco_dir / "val2017", args) for m in args.models]
    ref = rows[0]["ap"]
    print(f"\n{len(image_ids)} COCO val2017 images, CPU, {args.threads} threads")
    print(f"{'model':40s} {'AP':>6s} {'AP50':>6s} {'dAP':>7s} {'MB':>6s} {'ms':>7s}")
    for r in rows:
        print(f"{r['model']:40s} {r['ap']:6.3f} {r['ap50']:6.3f} {r['ap'] - ref:+7.3f} "
              f"{r['size_mb']:6.1f} {r['ms_median']:7.1f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
