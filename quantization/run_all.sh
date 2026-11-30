#!/usr/bin/env bash
# Run the whole quantization pipeline on the CPU, from the repository root:
#
#     bash quantization/run_all.sh
#
# Produces models/yolo11n-pose_<IMGSZ>_fp32.onnx and models/yolo11n-pose_<IMGSZ>_int8.onnx
# and prints an accuracy comparison. It never uses a GPU.
set -euo pipefail

IMGSZ="${IMGSZ:-320}"
COCO_DIR="${COCO_DIR:-datasets/coco}"
THREADS="${THREADS:-8}"
export CUDA_VISIBLE_DEVICES=""

cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
    python3 -m venv .venv || { echo "python3 -m venv failed: install python3-venv or use conda"; exit 1; }
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -r quantization/requirements.txt
fi
PY=.venv/bin/python

$PY -m quantization.prepare_coco --coco-dir "$COCO_DIR"
$PY -m quantization.export_onnx --weights yolo11n-pose.pt --imgsz "$IMGSZ"
$PY -m quantization.quantize_int8 --model "models/yolo11n-pose_${IMGSZ}_fp32.onnx" --coco-dir "$COCO_DIR"
$PY -m quantization.evaluate "models/yolo11n-pose_${IMGSZ}_fp32.onnx" \
    "models/yolo11n-pose_${IMGSZ}_int8.onnx" --coco-dir "$COCO_DIR" --threads "$THREADS" \
    --out "models/eval_${IMGSZ}.json"

ls -lh models/
