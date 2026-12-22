"""Inference bundle: load a saved DeepFER model, preprocess images, predict, benchmark.

Used by the notebook (real-time section), ``scripts/predict_example.py``, the
local web demo (``deepfer.serve``) and the webcam script.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from . import config as C
from .data import build_transforms, tta_view
from .face import FaceDetector, crop_face
from .models import build_model
from .train import pick_device


def open_photo(source) -> Image.Image:
    """Open an image file as RGB, turned upright (phones store the rotation as a tag)."""
    with Image.open(source) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def load_checkpoint(path: str | Path, device: str | torch.device | None = None):
    """Load ``models/best_model.pt`` and rebuild the trained model in eval mode."""
    device = torch.device(device) if device else pick_device()
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = build_model(arch, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt, device


class EmotionRecognizer:
    """End-to-end recognizer: cropped face -> 7-class emotion probabilities."""

    def __init__(self, model: torch.nn.Module, arch: str, kind: str, image_size: int,
                 device: str | torch.device = "cpu", tta: tuple[str, ...] = ("id", "flip"),
                 classes: list[str] | None = None):
        self.model = model
        self.arch = arch
        self.kind = kind
        self.image_size = image_size
        self.device = torch.device(device)
        self.tta = tuple(tta) if tta else ("id",)
        self.classes = classes or list(C.CLASSES)
        self._transforms = {
            mode: (build_transforms(kind, train=False, image_size=image_size) if mode == "id"
                   else tta_view(kind, image_size=image_size, mode=mode))
            for mode in self.tta
        }
        self.detector = None

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_checkpoint(cls, path: str | Path = C.MODELS_DIR / "best_model.pt",
                        device: str | torch.device | None = None,
                        tta: tuple[str, ...] | None = None) -> "EmotionRecognizer":
        model, ckpt, dev = load_checkpoint(path, device)
        return cls(
            model=model, arch=ckpt["arch"], kind=ckpt["kind"], image_size=ckpt["image_size"],
            device=dev, tta=tuple(tta) if tta is not None else tuple(ckpt.get("tta", ("id", "flip"))),
            classes=ckpt.get("classes", C.CLASSES),
        )

    # ------------------------------------------------------------------ preprocessing
    def _tensor(self, pil_img: Image.Image, mode: str) -> torch.Tensor:
        return self._transforms[mode](pil_img.convert("RGB"))

    @torch.no_grad()
    def _probs_for_tensor(self, x: torch.Tensor) -> np.ndarray:
        logits = self.model(x.to(self.device))
        return torch.softmax(logits, dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def predict_pil(self, pil_img: Image.Image, detect_face: bool = False,
                    include_faces: bool = False) -> dict:
        """Predict the emotion for a PIL image.

        If ``detect_face`` is True, the largest detected face is cropped first; when
        no face is found the whole image is classified and ``face_detected`` is False.
        """
        t0 = time.perf_counter()
        face_box = None
        face_detected = None
        faces: list[dict] = []
        if detect_face:
            if self.detector is None:
                self.detector = FaceDetector()
            boxes = self.detector.detect(pil_img)
            if boxes:
                face_detected = True
                if include_faces:
                    for b in boxes:
                        faces.append(self._classify_crop(crop_face(pil_img, b), b))
                face_box = boxes[0]
                target = crop_face(pil_img, boxes[0])
            else:
                face_detected = False
                target = pil_img.convert("RGB")
        else:
            target = pil_img.convert("RGB")
            face_box = (0, 0, target.width, target.height)

        probs = np.mean([self._probs_for_tensor(self._tensor(target, m).unsqueeze(0)) for m in self.tta], axis=0)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        order = np.argsort(probs)[::-1]
        result = {
            "emotion": self.classes[int(order[0])],
            "confidence": float(probs[order[0]]),
            "second_emotion": self.classes[int(order[1])],
            "second_confidence": float(probs[order[1]]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            "top3": [(self.classes[int(i)], float(probs[i])) for i in order[:3]],
            "face_detected": face_detected,
            "face_box": face_box,
            "n_faces": len(faces) if include_faces else (1 if face_box else 0),
            "latency_ms": latency_ms,
        }
        if include_faces:
            result["faces"] = faces
        return result

    def _classify_crop(self, crop: Image.Image, box: tuple[int, int, int, int]) -> dict:
        probs = np.mean([self._probs_for_tensor(self._tensor(crop, m).unsqueeze(0)) for m in self.tta], axis=0)
        order = np.argsort(probs)[::-1]
        return {
            "emotion": self.classes[int(order[0])],
            "confidence": float(probs[order[0]]),
            "probabilities": {c: float(p) for c, p in zip(self.classes, probs)},
            "face_box": box,
        }

    def predict_path(self, path: str | Path, detect_face: bool = False, include_faces: bool = False) -> dict:
        out = self.predict_pil(open_photo(path), detect_face=detect_face, include_faces=include_faces)
        out["path"] = str(path)
        return out


# ----------------------------------------------------------------------------- latency benchmarks
def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def benchmark_latency(recognizer: EmotionRecognizer, image_path: str | Path,
                      runs: int = 60, warmup: int = 10, batch_sizes=(1, 8, 32),
                      detect_face: bool = True) -> list[dict]:
    """Measure preprocessing, model and end-to-end latency (milliseconds).

    GPU timings are synchronised before/after each call; the reported numbers are
    single-process wall-clock latencies on the project machine.  ``batch_sizes``
    measures forward-pass throughput for batched face crops.
    """
    import pandas as pd

    dev = recognizer.device
    rows: list[dict] = []
    with Image.open(image_path) as im:
        pil = im.convert("RGB")

    # 1) preprocessing: PIL -> tensor (one view)
    tf = recognizer._transforms["id"]
    _ = tf(pil.resize((96, 96)))  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = tf(pil)
        times.append((time.perf_counter() - t0) * 1000)
    rows.append({"stage": "preprocess (PIL -> tensor)", "batch": 1, "median_ms": float(np.median(times)),
                 "p95_ms": float(np.percentile(times, 95)), "mean_ms": float(np.mean(times)),
                 "throughput_per_s": 1000.0 / float(np.mean(times))})

    # 2) model forward, batch sizes (single 48/96 px crop)
    x1 = tf(pil).unsqueeze(0).to(dev)
    for bs in batch_sizes:
        xb = x1.repeat(bs, 1, 1, 1).contiguous()
        with torch.no_grad():
            for _ in range(warmup):
                recognizer.model(xb)
            _sync(dev)
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                recognizer.model(xb)
                _sync(dev)
                times.append((time.perf_counter() - t0) * 1000)
        mean_ms = float(np.mean(times))
        rows.append({"stage": f"model forward (batch={bs})", "batch": bs,
                     "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                     "mean_ms": mean_ms, "per_image_ms": mean_ms / bs,
                     "throughput_per_s": bs * 1000.0 / mean_ms})

    # 3) face detection (Haar) on the test image
    if detect_face:
        if recognizer.detector is None:
            recognizer.detector = FaceDetector()
        for _ in range(warmup):
            recognizer.detector.detect(pil)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            boxes = recognizer.detector.detect(pil)
            times.append((time.perf_counter() - t0) * 1000)
        rows.append({"stage": "face detection (Haar cascade)", "batch": 1,
                     "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                     "mean_ms": float(np.mean(times)), "throughput_per_s": 1000.0 / float(np.mean(times)),
                     "faces_found": len(boxes)})

    # 4) end-to-end from a PIL image (detect + crop + model with TTA)
    for _ in range(warmup):
        recognizer.predict_pil(pil, detect_face=detect_face)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        recognizer.predict_pil(pil, detect_face=detect_face)
        times.append((time.perf_counter() - t0) * 1000)
    mean_ms = float(np.mean(times))
    rows.append({"stage": "end-to-end predict_pil (" + ("detect + TTA" if detect_face else "TTA only") + ")",
                 "batch": 1, "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
                 "mean_ms": mean_ms, "throughput_per_s": 1000.0 / mean_ms})

    return rows


def estimate_latency_from_probs(probs: np.ndarray, latency_ms: float) -> dict:
    """Convenience helper for the notebook: top-1 prediction plus latency."""
    order = np.argsort(probs)[::-1]
    return {"emotion": C.CLASSES[int(order[0])], "confidence": float(probs[order[0]]), "latency_ms": latency_ms}
