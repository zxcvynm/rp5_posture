"""Run the pose model on one image (or one camera frame) and judge the sitting posture.

    python -m scripts.analyze_image --model models/yolo11n-pose_320_int8.onnx --camera 0 --save out.jpg
    python -m scripts.analyze_image --model models/yolo11n-pose_320_int8.onnx --image photo.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from posture.analyzer import PostureAnalyzer
from posture.camera import Camera
from posture.visualize import draw_labels, draw_pose
from posture.yolo_pose import YoloPoseOnnx, largest_person


def grab_frame(index: int):
    with Camera(index) as cam:
        seq, frame = 0, None
        for _ in range(10):  # let auto exposure settle
            seq, frame = cam.read(seq)
            if frame is None:
                raise SystemExit(f"cannot read from camera {index}")
        return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--camera", type=int, help="V4L2 camera index, e.g. 0 for /dev/video0")
    p.add_argument("--view", choices=("auto", "front", "side"), default="auto")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--save", type=Path, help="write an annotated copy of the frame")
    args = p.parse_args()

    frame = cv2.imread(str(args.image)) if args.image else grab_frame(args.camera)
    if frame is None:
        raise SystemExit(f"cannot read {args.image}")

    model = YoloPoseOnnx(args.model, threads=args.threads)
    person = largest_person(model(frame, conf_thres=args.conf))
    if person is None:
        print("no person found")
        labels = ["no person"]
    else:
        result = PostureAnalyzer(view=args.view).analyze(person.keypoints)
        print(f"person score {person.score:.2f}, view {result.view}")
        for name, value in result.metrics.items():
            print(f"  {name:20s} {value:8.3f}")
        print("posture: good" if result.good else "posture issues:")
        for issue, msg in zip(result.issues, result.messages()):
            print(f"  - {issue.value}: {msg}")
        draw_pose(frame, person)
        labels = [f"view: {result.view}"] + ([i.value for i in result.issues] or ["good"])

    if args.save:
        draw_labels(frame, labels)
        cv2.imwrite(str(args.save), frame)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
