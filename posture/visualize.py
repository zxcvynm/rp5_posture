"""Drawing helpers: skeleton overlay and text that can include Hangul."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .yolo_pose import Detection

# COCO-17 limbs.
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
            (3, 5), (4, 6)]

Color = Tuple[int, int, int]  # BGR


def draw_pose(image: np.ndarray, det: Detection, conf_thres: float = 0.5,
              color: Color = (0, 200, 0)) -> np.ndarray:
    """Draw the box, skeleton and keypoints of one detection in place."""
    x1, y1, x2, y2 = (int(v) for v in det.box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    k = det.keypoints
    for a, b in SKELETON:
        if k[a, 2] >= conf_thres and k[b, 2] >= conf_thres:
            cv2.line(image, (int(k[a, 0]), int(k[a, 1])), (int(k[b, 0]), int(k[b, 1])),
                     color, 2, cv2.LINE_AA)
    for x, y, c in k:
        if c >= conf_thres:
            cv2.circle(image, (int(x), int(y)), 4, (0, 0, 255), -1, cv2.LINE_AA)
    return image


def draw_labels(image: np.ndarray, lines: Iterable[str], color: Color = (0, 0, 255)) -> np.ndarray:
    """Write ASCII text lines in the top-left corner (OpenCV cannot draw Hangul)."""
    for i, text in enumerate(lines):
        y = 28 + 28 * i
        cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return image


def find_korean_font() -> Optional[Path]:
    """A font file that can draw Hangul, or None (install one with: sudo apt install fonts-nanum)."""
    if shutil.which("fc-list"):
        out = subprocess.run(["fc-list", ":lang=ko", "file"], capture_output=True, text=True).stdout
        files = sorted({line.split(":")[0].strip() for line in out.splitlines() if line.strip()})
        bold = [f for f in files if "Bold" in f and "Extra" not in f]
        if bold or files:
            return Path((bold or files)[0])
    for candidate in ("C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"):
        if Path(candidate).exists():
            return Path(candidate)
    return None


class TextRenderer:
    """Draws text lines on a shaded background. Uses Pillow with a TrueType
    font when one is given (needed for Hangul), else OpenCV's ASCII font."""

    def __init__(self, font_path: Optional[Path] = None, size: int = 22):
        self.size = size
        self.font = None
        if font_path is not None:
            from PIL import ImageFont
            self.font = ImageFont.truetype(str(font_path), size)

    @property
    def unicode(self) -> bool:
        return self.font is not None

    def text_width(self, text: str) -> float:
        if self.font is not None:
            return self.font.getlength(text)
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, self.size / 30, 2)[0][0]

    def wrap(self, text: str, max_width: float) -> list:
        """Break text into lines no wider than max_width pixels (on spaces,
        or between characters for a word that is too long by itself)."""
        lines, line = [], ""
        for word in text.split():
            candidate = f"{line} {word}".strip()
            if self.text_width(candidate) <= max_width:
                line = candidate
                continue
            if line:
                lines.append(line)
            line = ""
            for ch in word:  # a single word wider than the line
                if self.text_width(line + ch) > max_width and line:
                    lines.append(line)
                    line = ""
                line += ch
        if line:
            lines.append(line)
        return lines

    def draw(self, image: np.ndarray, lines: Sequence[Tuple[str, Color]],
             origin: Tuple[int, int] = (10, 10)) -> np.ndarray:
        if not lines:
            return image
        if self.font is None:
            return self._draw_cv(image, lines, origin)
        from PIL import Image, ImageDraw

        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil, "RGBA")
        x, y = origin
        for text, color in lines:
            left, top, right, bottom = draw.textbbox((x, y), text, font=self.font)
            draw.rectangle((left - 6, top - 4, right + 6, bottom + 4), fill=(0, 0, 0, 160))
            draw.text((x, y), text, font=self.font, fill=tuple(reversed(color)))
            y = bottom + 10
        image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        return image

    def _draw_cv(self, image, lines, origin):
        scale = self.size / 30
        x, y = origin
        for text, color in lines:
            (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            overlay = image.copy()
            cv2.rectangle(overlay, (x - 6, y - 4), (x + w + 6, y + h + base + 4), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, image, 0.4, 0, dst=image)
            cv2.putText(image, text, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
            y += h + base + 14
        return image
