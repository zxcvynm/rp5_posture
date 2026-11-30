"""Live sitting-posture monitor: USB camera -> YOLO pose (ONNX) -> posture check -> screen.

    python -m scripts.run_camera                      # window on the Pi screen
    python -m scripts.run_camera --fullscreen
    python -m scripts.run_camera --headless --duration 20 --snapshot snap.jpg   # over SSH

Keys in the window: c = calibrate (sit upright and face the camera for 3 s),
q or Esc = quit. Calibration enables the checks that compare against your own
upright posture (head dropping forward, leaning in toward the screen).
"""
from __future__ import annotations

import argparse
import signal
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from posture.analyzer import (MESSAGES_EN, MESSAGES_KO, Baseline, Issue, PostureAnalyzer,
                              PostureMonitor, PostureResult)
from posture.camera import Camera
from posture.visualize import TextRenderer, draw_pose, find_korean_font
from posture.yolo_pose import Detection, YoloPoseOnnx, largest_person

WINDOW = "Posture"
GREEN, RED, YELLOW, WHITE, GRAY = (0, 200, 0), (0, 0, 255), (0, 220, 255), (255, 255, 255), (200, 200, 200)

UI = {  # key: (Korean, English)
    "good": ("바른 자세예요", "Good posture"),
    "no_person": ("사람이 보이지 않아요", "No person in view"),
    "calibrating": ("바르게 앉아 카메라를 보세요... {s}", "Sit upright, face the camera... {s}"),
    "calibrated": ("기준 자세를 저장했어요", "Upright posture saved"),
    "calib_failed": ("보정 실패: 정면에서 어깨가 보이게 앉아 주세요", "Calibration failed: face the camera"),
    "hint": ("c: 자세 보정   q: 종료", "c: calibrate   q: quit"),
}


def split_sentences(message: str) -> List[str]:
    """Show each sentence of a message on its own line so it fits a 640 px frame."""
    parts = [p.strip() for p in message.replace(". ", ".\n").splitlines()]
    return [p for p in parts if p]


def render(frame: np.ndarray, person: Optional[Detection],
           status: List[Tuple[str, Tuple[int, int, int]]], footer: str,
           text: TextRenderer, small: TextRenderer) -> np.ndarray:
    vis = frame.copy()
    if person is not None:
        bad = any(c == RED for _, c in status)
        draw_pose(vis, person, color=RED if bad else GREEN)
    text.draw(vis, status, origin=(12, 12))
    small.draw(vis, [(footer, GRAY)], origin=(12, vis.shape[0] - 30))
    return vis


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path("models/yolo11n-pose_320_int8.onnx"))
    p.add_argument("--camera", type=int, default=0, help="V4L2 index, 0 = /dev/video0")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--view", choices=("auto", "front", "side"), default="auto")
    p.add_argument("--conf", type=float, default=0.4, help="minimum person score")
    p.add_argument("--threads", type=int, default=2,
                   help="2 keeps up with the camera on a Pi 5 and runs cooler than 4")
    p.add_argument("--alert-after", type=float, default=3.0, help="seconds a problem must last")
    p.add_argument("--clear-after", type=float, default=1.5)
    p.add_argument("--hold", type=float, default=1.0,
                   help="keep showing the last person this many seconds after losing them")
    p.add_argument("--calib-seconds", type=float, default=3.0)
    p.add_argument("--calibrate-at-start", action="store_true")
    p.add_argument("--font", type=Path, help="TrueType font with Hangul (default: auto-detect)")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--headless", action="store_true", help="no window; print to the console")
    p.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until q)")
    p.add_argument("--snapshot", type=Path, help="save the last annotated frame on exit")
    args = p.parse_args()

    font = args.font or find_korean_font()
    text = TextRenderer(font, size=22)
    small = TextRenderer(font, size=14)
    lang = 0 if text.unicode else 1
    messages = MESSAGES_KO if text.unicode else MESSAGES_EN
    if font is None:
        print("no Korean font found (sudo apt install fonts-nanum); showing English messages")

    # Stop cleanly on Ctrl+C or `pkill -f scripts.run_camera`, also when started in
    # the background (where the shell makes the process ignore Ctrl+C).
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    model = YoloPoseOnnx(args.model, threads=args.threads, spin=False)
    analyzer = PostureAnalyzer(view=args.view)
    monitor = PostureMonitor(args.alert_after, args.clear_after)
    cam = Camera(args.camera, args.width, args.height, args.fps)
    print(f"model {args.model.name} ({model.imgsz} px), camera {cam.size[0]}x{cam.size[1]}, "
          f"{'headless' if args.headless else 'window'}")

    if not args.headless:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    start = time.monotonic()
    calib_until = start + args.calib_seconds if args.calibrate_at_start else None
    calib_samples: List[PostureResult] = []
    note, note_until = "", 0.0
    seq, fps, infer_ms = 0, 0.0, 0.0
    last_tick, last_state, last_print = start, "", start
    last = None  # (frame, person, status, footer) for the snapshot
    held: Optional[Tuple[Detection, float]] = None  # last seen person and when

    try:
        while True:
            seq, frame = cam.read(seq)
            if frame is None:
                print("camera stopped delivering frames")
                break
            t0 = time.monotonic()
            person = largest_person(model(frame, conf_thres=args.conf))
            infer_ms = (time.monotonic() - t0) * 1000
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - last_tick, 1e-6) if fps else 1 / max(now - last_tick, 1e-6)
            last_tick = now
            # Missing the person for a frame or two should not make the screen flicker.
            if person is not None:
                held = (person, now)
            elif held is not None and now - held[1] <= args.hold:
                person = held[0]
            result = analyzer.analyze(person.keypoints) if person is not None else None

            # Calibration: collect upright frames, then store the baseline.
            if calib_until is not None:
                if result is not None:
                    calib_samples.append(result)
                if now >= calib_until:
                    try:
                        analyzer.baseline = Baseline.from_results(calib_samples)
                        note = UI["calibrated"][lang]
                        print(f"calibrated: {analyzer.baseline}")
                    except ValueError:
                        note = UI["calib_failed"][lang]
                        print("calibration failed: no front-view frames")
                    note_until, calib_until, calib_samples = now + 3, None, []
                active: List[Issue] = []
            else:
                active = monitor.update(result, now)

            # What to show.
            if calib_until is not None:
                status = [(UI["calibrating"][lang].format(s=int(calib_until - now) + 1), YELLOW)]
            elif person is None:
                status = [(UI["no_person"][lang], WHITE)]
            elif active:
                status = [(line, RED) for i in active for line in split_sentences(messages[i])]
            else:
                status = [(UI["good"][lang], GREEN)]
            if note and now < note_until:
                status.append((note, YELLOW))
            view = result.view if result is not None else "-"
            footer = (f"FPS {fps:4.1f} | {infer_ms:3.0f} ms | view {view} | "
                      f"calib {'on' if analyzer.baseline else 'off'} | {UI['hint'][1]}")
            last = (frame, person, status, footer)

            if calib_until is not None:
                state = "calibrating"
            elif person is None:
                state = "no person"
            else:
                state = ", ".join(i.value for i in active) or "good"
            if state != last_state:
                print(f"[{now - start:6.1f}s] posture: {state}")
                last_state = state
            if args.headless and now - last_print >= 5:
                print(f"[{now - start:6.1f}s] FPS {fps:.1f}, inference {infer_ms:.0f} ms, view {view}, "
                      f"person {'yes' if person is not None else 'no'}")
                last_print = now

            if not args.headless:
                cv2.imshow(WINDOW, render(frame, person, status, footer, text, small))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("c") and calib_until is None:
                    calib_until, calib_samples = now + args.calib_seconds, []
            if args.duration and now - start >= args.duration:
                break
    except KeyboardInterrupt:
        print("stopping")
    finally:
        cam.close()
        if not args.headless:
            cv2.destroyAllWindows()
        if args.snapshot and last is not None:
            cv2.imwrite(str(args.snapshot), render(*last, text, small))
            print(f"saved {args.snapshot}")


if __name__ == "__main__":
    main()
