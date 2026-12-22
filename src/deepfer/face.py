"""Face detection and cropping for the real-time / photo inference pipeline.

The model itself expects a tightly cropped face (FER2013 style).  For photos
that are not pre-cropped we add a Haar-cascade frontal-face detector from
OpenCV, then crop a square region around each detected face with a small margin
before running emotion classification.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


class FaceDetector:
    """OpenCV Haar-cascade frontal face detector (CPU, no extra downloads)."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5,
                 min_size: tuple[int, int] = (32, 32), work_size: int = 640, check_size: int = 520):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.work_size = work_size
        self.check_size = check_size

    def _run(self, gray: np.ndarray, scale: float, min_side: tuple[float, float]) -> list[tuple[int, int, int, int]]:
        """Run the cascade on ``gray`` resized by ``scale``; boxes are returned in original pixels."""
        if scale != 1.0:
            h, w = gray.shape[:2]
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)),
                              interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        boxes = self.cascade.detectMultiScale(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
            minSize=(int(min_side[0]), int(min_side[1])),
        )
        out = [(int(x / scale), int(y / scale), int(bw / scale), int(bh / scale)) for (x, y, bw, bh) in boxes]
        return sorted(out, key=lambda b: b[2] * b[3], reverse=True)

    def detect(self, image) -> list[tuple[int, int, int, int]]:
        """Detect faces; returns boxes ``(x, y, w, h)`` sorted by area (largest first).

        Large photos are searched at two reduced sizes and only faces found at both are
        kept. At full size the cascade often marks clothing or background as a face, and
        such a false box can be larger than the real face.
        """
        if hasattr(image, "convert"):
            arr = np.asarray(image.convert("RGB"))
        else:
            arr = np.asarray(image)
        if arr.ndim == 2:
            gray = arr
        elif arr.shape[2] == 4:
            gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
        else:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        # Upscale very small images so the cascade can find faces in FER-sized crops.
        side = max(gray.shape[:2])
        if side < 160:
            return self._run(gray, 2.0, (self.min_size[0] * 2, self.min_size[1] * 2))
        if side <= self.work_size:
            return self._run(gray, 1.0, self.min_size)
        first = self._run(gray, self.work_size / side, self.min_size)
        second = self._run(gray, self.check_size / side, (24, 24))
        both = [b for b in first if any(_iou(b, c) >= 0.4 for c in second)]
        return both or first or second


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Overlap of two ``(x, y, w, h)`` boxes, from 0 to 1."""
    iw = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    ih = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(0, iw) * max(0, ih)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def crop_face(image, box: tuple[int, int, int, int], margin: float = 0.18) -> Image.Image:
    """Return a square PIL crop around ``box`` with a relative margin, clipped to the image."""
    if hasattr(image, "convert"):
        img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    x, y, w, h = box
    side = int(round(max(w, h) * (1 + 2 * margin)))
    cx, cy = x + w / 2.0, y + h / 2.0
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    left = max(0, min(left, img.width - 1))
    top = max(0, min(top, img.height - 1))
    right = min(img.width, left + side)
    bottom = min(img.height, top + side)
    return img.crop((left, top, right, bottom))
