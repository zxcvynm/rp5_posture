"""USB camera reader that always hands out the newest frame."""
from __future__ import annotations

import sys
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class Camera:
    """Reads frames in a background thread so slow inference never works on
    stale, buffered frames. Opens the camera the same way as camera_test.py:
    V4L2 backend (on Linux) at the requested size."""

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {index} (/dev/video{index})")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        failures = 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                failures += 1
                if failures > 50:  # about a second of failures: camera is gone
                    break
                time.sleep(0.02)
                continue
            failures = 0
            with self._cond:
                self._frame, self._seq = frame, self._seq + 1
                self._cond.notify_all()
        with self._cond:
            self._running = False
            self._cond.notify_all()

    def read(self, last_seq: int = 0, timeout: float = 3.0) -> Tuple[int, Optional[np.ndarray]]:
        """Wait for a frame newer than last_seq; (last_seq, None) if none arrives."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq or not self._running, timeout)
            if self._seq > last_seq:
                return self._seq, self._frame
            return last_seq, None

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()

    def __enter__(self) -> "Camera":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
