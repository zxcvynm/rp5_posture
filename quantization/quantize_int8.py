"""Post-training static INT8 quantization of an exported YOLO pose ONNX model.

Runs on the CPU with ONNX Runtime and never touches a GPU.

    python -m quantization.quantize_int8 --model models/yolo11n-pose_320_fp32.onnx \
        --coco-dir datasets/coco

Calibration images come from the COCO split made by prepare_coco.py and/or any
folders passed with --calib-dir (for example frames captured by the Pi camera,
which match the real scene best).

The pose head ends with decoding math (DFL, anchor offsets, strides, sigmoid)
whose outputs mix pixel coordinates and 0..1 scores in one tensor. Quantizing
that part to 8 bits destroys the scores, so by default it stays in FP32
(--exclude decode) while the head's conv branches are quantized.
--exclude head keeps the whole head in FP32, which is slower but can be more
accurate; --exclude none quantizes everything.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Iterator, List, Optional  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
from onnxruntime.quantization import (  # noqa: E402
    CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: E402

from posture.yolo_pose import preprocess  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MODULE_RE = re.compile(r"^/model\.(\d+)/")
# Conv branches of the head (box cv2, class cv3, keypoint cv4), e.g. /model.23/cv4.0/...
BRANCH_RE = re.compile(r"^/model\.\d+/cv\d+\.")
METHODS = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
           "percentile": CalibrationMethod.Percentile}
ACTIVATION_TYPES = {"uint8": QuantType.QUInt8, "int8": QuantType.QInt8}


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed images to the calibrator one at a time."""

    def __init__(self, paths: List[Path], input_name: str, imgsz: int):
        self.paths, self.input_name, self.imgsz = paths, input_name, imgsz
        self.used = 0
        self._it: Optional[Iterator[Path]] = None
        self.rewind()

    def get_next(self):
        for path in self._it:
            image = cv2.imread(str(path))
            if image is None:
                print(f"[warn] cannot read {path}, skipping")
                continue
            self.used += 1
            tensor, _ = preprocess(image, self.imgsz)
            return {self.input_name: tensor}
        return None

    def rewind(self):
        self._it = iter(self.paths)


def calibration_images(coco_dir: Optional[Path], extra_dirs: List[Path], limit: int) -> List[Path]:
    paths: List[Path] = []
    if coco_dir is not None:
        with open(coco_dir / "splits.json", encoding="utf-8") as f:
            paths += [coco_dir / "val2017" / name for name in json.load(f)["calib"]]
    for d in extra_dirs:
        paths += sorted(p for p in d.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit("no calibration images: pass --coco-dir and/or --calib-dir")
    return paths[:limit] if limit else paths


def nodes_to_exclude(model: onnx.ModelProto, mode: str) -> List[str]:
    """Names of pose-head nodes to keep in FP32 (Ultralytics names nodes /model.N/...)."""
    if mode == "none":
        return []
    indices = [int(m.group(1)) for n in model.graph.node for m in [MODULE_RE.match(n.name)] if m]
    if not indices:
        raise SystemExit("no '/model.N/' node names found; is this an Ultralytics export? "
                         "Use --exclude none to quantize everything.")
    prefix = f"/model.{max(indices)}/"
    head = [n for n in model.graph.node if n.name.startswith(prefix)]
    if mode == "head":
        return [n.name for n in head]
    # decode: everything in the head outside the conv branches (reshapes, DFL,
    # sigmoid, anchor/stride math, concats); the branches stay INT8.
    return [n.name for n in head if not BRANCH_RE.match(n.name)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="FP32 ONNX from export_onnx.py")
    p.add_argument("--output", type=Path, help="default: <model> with _fp32 -> _int8")
    p.add_argument("--coco-dir", type=Path, help="folder prepared by prepare_coco.py")
    p.add_argument("--calib-dir", type=Path, action="append", default=[],
                   help="extra folder of calibration images (repeatable)")
    p.add_argument("--num-calib", type=int, default=300, help="0 = use all")
    p.add_argument("--method", choices=METHODS, default="minmax")
    p.add_argument("--percentile", type=float, default=99.999)
    p.add_argument("--exclude", choices=("decode", "head", "none"), default="decode")
    p.add_argument("--activation", choices=ACTIVATION_TYPES, default="uint8")
    p.add_argument("--no-per-channel", action="store_true")
    args = p.parse_args()

    out = args.output or args.model.with_name(args.model.stem.replace("_fp32", "") + "_int8.onnx")
    pre = out.with_name(out.stem + ".pre.onnx")

    t0 = time.perf_counter()
    quant_pre_process(str(args.model), str(pre))  # shape inference + safe graph cleanup
    model = onnx.load(str(pre))
    inp = model.graph.input[0]
    imgsz = inp.type.tensor_type.shape.dim[2].dim_value
    excluded = nodes_to_exclude(model, args.exclude)
    paths = calibration_images(args.coco_dir, args.calib_dir, args.num_calib)
    reader = ImageCalibrationReader(paths, inp.name, imgsz)
    print(f"[quantize] {len(paths)} calibration images, imgsz {imgsz}, "
          f"method {args.method}, {len(excluded)} nodes kept in FP32 ({args.exclude})")

    extra = {"CalibPercentile": args.percentile} if args.method == "percentile" else {}
    quantize_static(
        model_input=str(pre),
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=not args.no_per_channel,
        activation_type=ACTIVATION_TYPES[args.activation],
        weight_type=QuantType.QInt8,
        calibrate_method=METHODS[args.method],
        nodes_to_exclude=excluded,
        extra_options=extra,
    )
    pre.unlink(missing_ok=True)

    meta = {"source": str(args.model), "calib_images": reader.used, "method": args.method,
            "exclude": args.exclude, "excluded_nodes": len(excluded),
            "activation": args.activation, "per_channel": not args.no_per_channel,
            "seconds": round(time.perf_counter() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"[quantize] {out} ({out.stat().st_size / 1e6:.1f} MB, "
          f"FP32 was {args.model.stat().st_size / 1e6:.1f} MB) in {meta['seconds']} s")


if __name__ == "__main__":
    main()
