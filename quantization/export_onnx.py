"""Export a YOLO pose checkpoint to a fixed-size FP32 ONNX model (CPU only).

    python -m quantization.export_onnx --weights yolo11n-pose.pt --imgsz 320
"""
import os

# Exporting needs no GPU. Hide every GPU so nothing can grab one by accident.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="yolo11n-pose.pt",
                   help="Ultralytics checkpoint; official names download automatically")
    p.add_argument("--imgsz", type=int, default=320,
                   help="square input size; smaller is faster on the Pi CPU")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--out-dir", type=Path, default=Path("models"))
    args = p.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    exported = Path(model.export(format="onnx", imgsz=args.imgsz, opset=args.opset,
                                 simplify=True, dynamic=False, batch=1, device="cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / f"{Path(args.weights).stem}_{args.imgsz}_fp32.onnx"
    shutil.move(str(exported), dest)
    print(f"[export] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
