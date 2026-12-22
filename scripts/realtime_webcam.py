"""Real-time webcam facial emotion demo (OpenCV + the saved DeepFER model).

Usage
-----
    python scripts/realtime_webcam.py                     # camera 0, detect every 2nd frame
    python scripts/realtime_webcam.py --camera 1 --skip 2 --smooth 0.6
    python scripts/realtime_webcam.py --width 960 --height 540 --min-confidence 0.55

Design
------
* Face detection (Haar) and classification run every ``--skip`` + 1 frames; in
  between, the last annotated boxes/labels are reused, so the preview stays smooth.
* Predictions for the largest face are smoothed with an exponential moving
  average (``--smooth``) to reduce label flicker; set 0 to disable.
* Press ``q`` or ``Esc`` to quit.

IMPORTANT: this script requires a camera. It was **not** executed in the headless
build session; the recognizer, detector and latency path it calls are the ones
tested in the notebook and CLI. Treat the first run as a smoke test.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfer import config as C  # noqa: E402

C.set_torch_home()

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from deepfer.face import FaceDetector, crop_face  # noqa: E402
from deepfer.infer import EmotionRecognizer  # noqa: E402

COLORS = {
    "angry": (82, 111, 231), "disgust": (125, 177, 138), "fear": (123, 91, 108), "happy": (76, 180, 233),
    "neutral": (141, 140, 127), "sad": (155, 124, 74), "surprise": (143, 157, 42),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepFER real-time webcam demo")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--skip", type=int, default=2, help="run inference every N+1 frames (0 = every frame)")
    ap.add_argument("--smooth", type=float, default=0.6, help="weight of the previous average (0 = no smoothing, higher = steadier but slower to react)")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--min-confidence", type=float, default=0.55, help="below this, show 'uncertain'")
    ap.add_argument("--checkpoint", default=str(C.MODELS_DIR / "best_model.pt"))
    ap.add_argument("--no-tta", action="store_true", help="single-view inference (faster)")
    args = ap.parse_args(argv)

    rec = EmotionRecognizer.from_checkpoint(args.checkpoint, tta=("id",) if args.no_tta else None)
    det = FaceDetector()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}. This demo needs a webcam; try --camera 0/1.", file=sys.stderr)
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ema: np.ndarray | None = None
    ema_label = ""
    cached: list[tuple[tuple[int, int, int, int], str, float]] = []
    frame_i = 0
    fps_t0, fps_n = time.perf_counter(), 0
    fps = 0.0
    print("DeepFER webcam: press q or Esc to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed; stopping.", file=sys.stderr)
                break
            frame_i += 1
            if frame_i % (args.skip + 1) == 1 or frame_i == 1:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                boxes = det.detect(rgb)
                new_cache: list[tuple[tuple[int, int, int, int], str, float]] = []
                if boxes:
                    # classify the largest face; smooth its probabilities over time
                    box = boxes[0]
                    crop = crop_face(rgb, box)
                    probs = np.mean([rec._probs_for_tensor(rec._tensor(crop, m).unsqueeze(0)) for m in rec.tta], axis=0)
                    ema = probs if ema is None else (1 - args.smooth) * probs + args.smooth * ema
                    ema_label = rec.classes[int(np.argmax(ema))]
                    conf = float(np.max(ema))
                    label = f"{ema_label} {conf:.2f}" if conf >= args.min_confidence else f"uncertain {conf:.2f}"
                    new_cache.append((box, label, conf))
                    for b in boxes[1:]:
                        new_cache.append((b, "face", 0.0))
                else:
                    ema = None
                cached = new_cache
            # draw cached boxes/labels
            for (x, y, w, h), label, conf in cached:
                emo = label.split()[0]
                col = COLORS.get(emo, (42, 157, 143))
                cv2.rectangle(frame, (x, y), (x + w, y + h), col, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                y0 = max(0, y - th - 10)
                cv2.rectangle(frame, (x, y0), (x + tw + 12, y0 + th + 10), (27, 42, 65), -1)
                cv2.putText(frame, label, (x + 6, y0 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            fps_n += 1
            if fps_n >= 10:
                fps = fps_n / (time.perf_counter() - fps_t0)
                fps_t0, fps_n = time.perf_counter(), 0
            cv2.putText(frame, f"DeepFER | {fps:.1f} FPS | inference every {args.skip + 1} frame(s)", (12, frame.shape[0] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("DeepFER: facial emotion recognition (q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
