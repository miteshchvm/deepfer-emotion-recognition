"""Dependency-free local web demo for DeepFER (stdlib http.server only).

Usage
-----
    python -m deepfer.serve --port 7861
    # then open http://127.0.0.1:7861/

The page lets you upload an image (or pick a bundled sample); the server runs the
selected DeepFER model with face detection and flip TTA, draws the detected face
box, and returns the predicted emotion with probabilities and latency.

Privacy: every image is processed in memory and never written to disk. This is a
local demo: it limits uploads to 20 MB but has no authentication or rate limiting and
must not be exposed to the public internet.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from . import config as C
from .infer import EmotionRecognizer, open_photo

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_BODY_BYTES = MAX_IMAGE_BYTES * 4 // 3 + 4096  # the page sends images as base64 text, which is a third larger

PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepFER: facial emotion recognition demo</title>
<style>
  :root { --navy:#1B2A41; --teal:#2A9D8F; --coral:#E76F51; --amber:#E9B44C; --grey:#6B7280; --line:#E2E8F0; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: "Segoe UI", Calibri, Arial, sans-serif; color:#1F2937; background:#F4F6F9; }
  header { background: linear-gradient(135deg,#152238,#1B2A41 60%,#24405E); color:#fff; padding:26px 34px 22px; }
  header h1 { margin:0 0 6px; font-size:26px; letter-spacing:-0.02em; }
  header p { margin:0; color:#BFD6E8; font-size:13.5px; max-width:900px; line-height:1.5; }
  .badge { display:inline-block; font-size:10.5px; letter-spacing:.14em; text-transform:uppercase; color:#8FD3CA; font-weight:700; margin-bottom:8px; }
  main { max-width:1080px; margin: 24px auto 40px; padding: 0 20px; display:grid; grid-template-columns: 1fr 1fr; gap:22px; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:20px; box-shadow:0 2px 10px rgba(27,42,65,.05); }
  .card h2 { margin:0 0 12px; font-size:15px; color:var(--navy); }
  .drop { border:2px dashed #C7D2E0; border-radius:12px; padding:22px; text-align:center; color:var(--grey); font-size:13px; transition:.15s; }
  .drop.drag { border-color:var(--teal); background:#F0F7F6; }
  .drop input { margin-top:10px; }
  .samples { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
  .samples button { border:1px solid var(--line); background:#F8FAFC; border-radius:9px; padding:7px 11px; font-size:12px; cursor:pointer; color:var(--navy); }
  .samples button:hover { border-color:var(--teal); color:#1F6F68; }
  .annotated { display:block; max-width:100%; max-height:250px; margin:0 auto 12px; border-radius:10px; border:1px solid var(--line); }
  #preview { width:100%; border-radius:10px; margin-top:14px; display:none; border:1px solid var(--line); }
  .emotion { font-size:32px; font-weight:800; color:var(--navy); margin:4px 0 2px; text-transform:capitalize; }
  .conf { font-size:13px; color:var(--grey); margin-bottom:14px; }
  .row { display:flex; align-items:center; gap:10px; margin:7px 0; font-size:12.5px; }
  .row .name { width:74px; color:var(--navy); font-weight:600; }
  .bar { flex:1; height:10px; background:#EEF2F6; border-radius:6px; overflow:hidden; }
  .bar > span { display:block; height:100%; background:linear-gradient(90deg,#2A9D8F,#3FB7A7); border-radius:6px; }
  .row .val { width:48px; text-align:right; color:var(--grey); font-variant-numeric:tabular-nums; }
  .meta { margin-top:14px; padding-top:12px; border-top:1px solid var(--line); font-size:11.5px; color:var(--grey); line-height:1.6; }
  .error { color:#B42318; background:#FEF3F2; border:1px solid #FECDCA; padding:10px 12px; border-radius:9px; font-size:12.5px; margin-top:10px; display:none; }
  button.primary { background:var(--navy); color:#fff; border:0; padding:11px 18px; border-radius:9px; font-size:13px; font-weight:600; cursor:pointer; margin-top:12px; }
  button.primary:disabled { opacity:.5; cursor:wait; }
  footer { max-width:1080px; margin:0 auto 34px; padding:0 20px; font-size:11.5px; color:var(--grey); line-height:1.6; }
  .pill { display:inline-block; background:#F0F7F6; color:#1F6F68; border-radius:999px; padding:3px 9px; font-size:11px; font-weight:600; margin-right:5px; }
</style>
</head>
<body>
<header>
  <div class="badge">DeepFER · Module 11 · Deep Learning for Computer Vision</div>
  <h1>Facial emotion recognition: live demo</h1>
  <p>Upload a face photo (or use a bundled sample). The app finds the faces, labels each one with one of seven expressions, and shows the full result for the largest face. Everything is processed in memory on this machine; nothing is stored.</p>
</header>
<main>
  <section class="card">
    <h2>1 · Choose an image</h2>
    <div class="drop" id="drop">
      Drop an image here, or
      <input type="file" id="file" accept="image/*">
      <div class="samples" id="samples"></div>
    </div>
    <img id="preview" alt="uploaded image">
    <div class="error" id="error"></div>
  </section>
  <section class="card">
    <h2>2 · Prediction</h2>
    <div id="out">
      <p style="color:#6B7280;font-size:13px">No image yet. Upload a photo or pick a sample on the left.</p>
    </div>
  </section>
</main>
<footer>
  <span class="pill">expression ≠ emotion</span><span class="pill">educational demo</span><span class="pill">no storage</span><br>
  DeepFER predicts a posed facial expression from a 48×48-style crop; it does not measure a person's internal state and must not be used for decisions about people (hiring, credit, policing, education or health). FER2013 is a small, noisy benchmark; see the report for limitations. · <code>reports/DeepFER_Report.pdf</code>
</footer>
<script>
const $ = (s) => document.querySelector(s);
let sampleList = [];
async function init() {
  try {
    const r = await fetch('/samples'); const j = await r.json(); sampleList = j.samples || [];
    const box = $('#samples');
    sampleList.forEach(s => {
      const b = document.createElement('button');
      b.textContent = s.label; b.onclick = () => predictSample(s.path);
      box.appendChild(b);
    });
  } catch (e) {}
}
function showError(msg) { const el = $('#error'); el.textContent = msg; el.style.display = 'block'; setTimeout(() => el.style.display = 'none', 6000); }
function renderResult(j, dataUrl) {
  const order = Object.entries(j.probabilities).sort((a,b) => b[1]-a[1]);
  const rows = order.map(([k,v]) => `<div class="row"><span class="name">${k}</span><span class="bar"><span style="width:${(v*100).toFixed(1)}%"></span></span><span class="val">${(v*100).toFixed(1)}%</span></div>`).join('');
  const faceNote = j.face_detected === false ? 'No face detected: the whole image was classified. For best results, upload a clear frontal face photo.' : (j.n_faces > 1 ? `${j.n_faces} faces found. The bars show the largest one, in the thicker box.` : 'Face detected, cropped and classified with flip TTA.');
  $('#out').innerHTML = `
    <img class="annotated" src="${dataUrl}" alt="annotated image">
    <div class="emotion">${j.emotion}</div>
    <div class="conf">confidence ${(j.confidence*100).toFixed(1)}% · runner-up ${j.second_emotion} (${(j.second_confidence*100).toFixed(1)}%) · ${j.latency_ms.toFixed(0)} ms</div>
    ${rows}
    <div class="meta">${faceNote}<br>Model: ${j.model} · input ${j.image_size}×${j.image_size} · TTA: ${j.tta.join(' + ')}</div>`;
  if (window.innerWidth <= 860) $('#out').scrollIntoView({behavior: 'smooth', block: 'nearest'});
}
async function predictSample(path) {
  try {
    $('#out').innerHTML = '<p style="color:#6B7280;font-size:13px">Running…</p>';
    const r = await fetch('/predict-sample', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({path})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || 'prediction failed');
    renderResult(j, j.image);
  } catch (e) { showError(e.message); }
}
async function predictFile(file) {
  if (!file) return;
  if (file.size > 20*1024*1024) { showError('Image is larger than 20 MB. Please upload a smaller file.'); return; }
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      $('#out').innerHTML = '<p style="color:#6B7280;font-size:13px">Running…</p>';
      const r = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({image: reader.result})});
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || 'prediction failed');
      renderResult(j, j.image);
    } catch (e) { showError(e.message); $('#out').innerHTML = '<p style="color:#6B7280;font-size:13px">No result.</p>'; }
  };
  reader.readAsDataURL(file);
}
$('#file').addEventListener('change', (e) => { predictFile(e.target.files[0]); e.target.value = ''; });
const drop = $('#drop');
['dragover','dragenter'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', (e) => { if (e.dataTransfer.files.length) predictFile(e.dataTransfer.files[0]); });
init();
</script>
</body>
</html>
"""


def _annotate(rgb: np.ndarray, faces: list[tuple]) -> np.ndarray:
    """Draw ``(box, label)`` pairs; the first one is the main face and gets the thicker box."""
    out = np.ascontiguousarray(rgb.copy())
    shrink = 1000 / max(out.shape[:2])  # the page shows a small image; full-size photos would hide the label
    if shrink < 1:
        out = cv2.resize(out, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
        faces = [(tuple(v * shrink for v in box), label) for box, label in faces]
    scale = max(1, round(240 / max(out.shape[:2])))  # enlarge tiny crops so the label does not cover the face
    if scale > 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    zoom = max(1.0, max(out.shape[:2]) / 640)  # keeps the label readable after the page shrinks the image
    font, thick = 0.52 * zoom, max(1, round(zoom))
    for i, (box, label) in enumerate(faces):
        x, y, w, h = (int(v * scale) for v in box)
        cv2.rectangle(out, (x, y), (x + w, y + h), (42, 157, 143), (2 if i else 4) * thick if len(faces) > 1 else 2 * thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        y0 = max(0, y - th - 10)
        cv2.rectangle(out, (x, y0), (x + tw + 10, y0 + th + 10), (27, 42, 65), -1)
        cv2.putText(out, label, (x + 5, y0 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def _to_data_url(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class DemoHandler(BaseHTTPRequestHandler):
    recognizer: EmotionRecognizer | None = None
    model_label: str = "DeepFER"
    samples: list[dict] = []

    def log_message(self, fmt, *args):  # quieter console
        print(f"[serve] {self.address_string()} {fmt % args}")

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, json.dumps({"ok": True, "model": self.model_label}).encode())
        if self.path == "/samples":
            return self._send(200, json.dumps({"samples": self.samples}).encode())
        return self._send(404, json.dumps({"error": "not found"}).encode())

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY_BYTES:
                self.close_connection = True
                return self._send(413, json.dumps({"error": "image too large (max 20 MB)"}).encode())
            raw = self.rfile.read(length)
            rec = self.recognizer
            if self.path == "/predict-sample":
                payload = json.loads(raw or b"{}")
                rel = str(payload.get("path", ""))
                allowed = {s["path"] for s in self.samples}
                if rel not in allowed:
                    return self._send(400, json.dumps({"error": "unknown sample"}).encode())
                path = C.ROOT / rel
                pil = open_photo(path)
            elif self.path == "/predict":
                if self.headers.get("Content-Type", "").startswith("image/"):
                    pil = open_photo(io.BytesIO(raw))
                else:
                    payload = json.loads(raw or b"{}")
                    data = str(payload.get("image", ""))
                    if "," in data:
                        data = data.split(",", 1)[1]
                    pil = open_photo(io.BytesIO(base64.b64decode(data)))
            else:
                return self._send(404, json.dumps({"error": "not found"}).encode())

            res = rec.predict_pil(pil, detect_face=True, include_faces=True)
            annotated = _annotate(np.asarray(pil), [(f["face_box"], f"{f['emotion']} {f['confidence']:.2f}") for f in res["faces"]])
            out = {
                "emotion": res["emotion"], "confidence": res["confidence"],
                "second_emotion": res["second_emotion"], "second_confidence": res["second_confidence"],
                "probabilities": res["probabilities"], "face_detected": res["face_detected"],
                "face_box": res["face_box"], "n_faces": res["n_faces"], "latency_ms": res["latency_ms"],
                "model": self.model_label, "image_size": rec.image_size, "tta": list(rec.tta),
                "image": _to_data_url(annotated),
            }
            return self._send(200, json.dumps(out).encode())
        except UnidentifiedImageError:
            return self._send(400, json.dumps({"error": "this file is not an image the demo can read; use JPG or PNG"}).encode())
        except Exception as exc:  # keep the demo alive on bad input
            return self._send(400, json.dumps({"error": f"could not process image: {exc}"}).encode())


class DemoServer(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, reuse would let two demos share one port and the old one would answer
    daemon_threads = True


def build_server(host: str = "127.0.0.1", port: int = 7861, checkpoint: str | Path | None = None,
                 device: str | None = None, samples: bool = True) -> ThreadingHTTPServer:
    """Create the HTTP server with the model loaded (blocking call is ``serve_forever``)."""
    ckpt = Path(checkpoint) if checkpoint else C.MODELS_DIR / "best_model.pt"
    rec = EmotionRecognizer.from_checkpoint(ckpt, device=device)
    import torch

    portrait = C.ROOT / "data" / "demo" / "astronaut.png"
    if portrait.exists():
        rec.predict_pil(open_photo(portrait), detect_face=True)  # warm-up, so the first click is fast
    DemoHandler.recognizer = rec
    DemoHandler.model_label = f"{rec.arch} (image {rec.image_size}px, TTA {'+'.join(rec.tta)})"
    demo_samples: list[dict] = []
    if samples:
        demo_dir = C.ROOT / "data" / "demo"
        for rel, label in [
            ("data/demo/astronaut.png", "NASA portrait"),
            ("data/demo/group_scene_synthetic.png", "Synthetic 3-face scene"),
        ]:
            if (C.ROOT / rel).exists():
                demo_samples.append({"path": rel, "label": label})
        crop_dir = demo_dir / "sample_crops"
        if crop_dir.exists():
            for p in sorted(crop_dir.glob("*.jpg"))[:4]:
                demo_samples.append({"path": p.relative_to(C.ROOT).as_posix(), "label": p.stem.split("_")[0]})
        # a known-hard example: first misclassified image, if exported
        results = C.MODELS_DIR / "test_predictions.csv"
        if results.exists():
            import pandas as pd

            df = pd.read_csv(results)
            errs = df[~df["correct"]].sort_values("confidence", ascending=False).head(2)
            for _, row in errs.iterrows():
                if not (C.ROOT / row["rel_path"]).exists():  # needs the FER2013 images
                    continue
                demo_samples.append({"path": row["rel_path"], "label": f"hard example (true {row['true']})"})
    DemoHandler.samples = demo_samples
    return DemoServer((host, port), DemoHandler)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="DeepFER local web demo")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        server = build_server(args.host, args.port, args.checkpoint, args.device)
    except OSError:
        raise SystemExit(f"Port {args.port} is already in use, probably by a demo that is still running. "
                         f"Close that window first, or start this one with --port {args.port + 1}.")
    print(f"DeepFER demo ready at http://{args.host}:{args.port}/  (model loaded in {time.perf_counter() - t0:.1f}s; Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping…")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
