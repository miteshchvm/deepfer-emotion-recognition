"""CLI demo: score one or more images with the saved DeepFER model.

Usage
-----
    python scripts/predict_example.py                       # bundled sample crops
    python scripts/predict_example.py data/demo/astronaut.png --detect-face
    python scripts/predict_example.py path/to/folder/ --out predictions.csv --json

Prints predicted emotion, confidence, top-3 probabilities and per-image latency.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deepfer import config as C  # noqa: E402

C.set_torch_home()

import pandas as pd  # noqa: E402

from deepfer.infer import EmotionRecognizer  # noqa: E402


def collect(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_dir():
            out.extend(sorted([f for f in p.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]))
        elif p.exists():
            out.append(p)
        else:
            print(f"warning: not found: {raw}", file=sys.stderr)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Predict facial emotion with the saved DeepFER model")
    ap.add_argument("paths", nargs="*", help="image files or folders (default: the bundled NASA portrait, with face detection)")
    ap.add_argument("--checkpoint", default=str(C.MODELS_DIR / "best_model.pt"))
    ap.add_argument("--detect-face", action="store_true", help="run Haar-cascade face detection and crop the largest face first")
    ap.add_argument("--no-tta", action="store_true", help="disable flip test-time augmentation")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    ap.add_argument("--out", default=None, help="write results to a CSV file")
    args = ap.parse_args(argv)

    if not args.paths:
        args.paths = ["data/demo/astronaut.png"]
        args.detect_face = True

    images = collect(args.paths)
    if not images:
        print("No images found. Pass one or more files/folders.", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    rec = EmotionRecognizer.from_checkpoint(args.checkpoint, device=args.device,
                                            tta=("id",) if args.no_tta else None)
    load_s = time.perf_counter() - t0
    rows = []
    for p in images:
        res = rec.predict_path(p, detect_face=args.detect_face)
        rows.append({
            "file": p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p),
            "emotion": res["emotion"], "confidence": round(res["confidence"], 4),
            "second": res["second_emotion"], "second_confidence": round(res["second_confidence"], 4),
            "face_detected": res["face_detected"], "latency_ms": round(res["latency_ms"], 2),
            **{f"p_{k}": round(v, 4) for k, v in res["probabilities"].items()},
        })
        if not args.json:
            top3 = ", ".join(f"{e} {c*100:.1f}%" for e, c in res["top3"])
            print(f"{rows[-1]['file']}")
            print(f"  -> {res['emotion']} ({res['confidence']*100:.1f}%)  |  {top3}  |  {res['latency_ms']:.1f} ms"
                  + ("" if res["face_detected"] is not False else "  [no face detected: full image used]"))

    df = pd.DataFrame(rows)
    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"\nSaved {len(df)} predictions to {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")

    if args.json:
        print(json.dumps({"model": args.checkpoint, "load_seconds": round(load_s, 2), "predictions": rows}, indent=2))
    else:
        print(f"\nModel: {rec.arch} · image {rec.image_size}px · TTA {'+'.join(rec.tta)} · device {rec.device} · loaded in {load_s:.1f}s")
        print(f"Scored {len(df)} image(s); mean latency {df['latency_ms'].mean():.1f} ms/image.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
