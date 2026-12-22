"""Notebook cells, Part 3: checkpoints, leakage-audited evaluation, robustness, Grad-CAM, real-time pipeline, summary."""
from __future__ import annotations


def add(md, code) -> None:
    # ===================================================================== LEAKAGE EVALUATION
    md(r"""
## 9. Full test and clean test: the effect of copied images

Section 2 showed that 542 of the 7,066 test images (7.67%) have an exact copy in the training pool. After the 90/10 split, 491 of these copies are among the 24,804 images used for training. I call those test images "seen" and the other 6,575 "unseen" or "clean". A model could get the seen images right by remembering them, so this section compares three scores:

- the full test (7,066 images)
- the clean test (6,575 images), which is the number to use for new faces
- the 491 seen images, overall and by emotion

A higher score on seen images does not prove memorisation, because the copied images may also be easier. The HOG model from Section 4 helps here, since it can hardly memorise single images.
""")

    code(r'''
# ----------------------------------------------------------------------------- seen vs unseen
metrics_test_seen = {k: E.compute_metrics(y_test[seen_mask], r["prob"].argmax(1)[seen_mask], r["prob"][seen_mask]) for k, r in test_runs.items()}

leak_rows = []
for key, name in [("cnn", "DeepFER-CNN"), ("mnet", "MobileNetV3-Small FT"), ("ensemble", "Ensemble")]:
    full = metrics_test[key]
    clean = metrics_test_clean[key]
    seen_m = metrics_test_seen[key]
    leak_rows.append({
        "key": key, "model": name,
        "full_test_acc": full["accuracy"], "clean_test_acc": clean["accuracy"],
        "full_macro_f1": full["macro_f1"], "clean_macro_f1": clean["macro_f1"],
        "seen_acc": seen_m["accuracy"], "unseen_acc": clean["accuracy"],
        "seen_minus_unseen_pp": (seen_m["accuracy"] - clean["accuracy"]) * 100,
        "full_minus_clean_pp": (full["accuracy"] - clean["accuracy"]) * 100,
    })
leak_df = pd.DataFrame(leak_rows)
display(leak_df.drop(columns=["key"]).style.format({c: "{:.4f}" for c in leak_df.columns if c not in ("key", "model", "seen_minus_unseen_pp", "full_minus_clean_pp")}
                             | {"seen_minus_unseen_pp": "{:+.2f}", "full_minus_clean_pp": "{:+.2f}"})
        .set_caption("Table 8: Full test vs leakage-audited test; accuracy on seen (491) vs unseen (6,575) test images"))

# per-class seen vs unseen accuracy for the selected model
sel_seen_pred = sel_pred[seen_mask]
sel_unseen_pred = sel_pred[clean_mask]
cls_rows = []
for c in C.CLASSES:
    i = C.CLASS_TO_IDX[c]
    s = y_test[seen_mask] == i
    u = y_test[clean_mask] == i
    cls_rows.append({
        "emotion": c, "n_seen": int(s.sum()), "acc_seen": float((sel_seen_pred[s] == i).mean()) if s.any() else np.nan,
        "n_unseen": int(u.sum()), "acc_unseen": float((sel_unseen_pred[u] == i).mean()),
    })
cls_leak = pd.DataFrame(cls_rows)
display(cls_leak.style.format({"n_seen": "{:,}", "acc_seen": "{:.3f}", "n_unseen": "{:,}", "acc_unseen": "{:.3f}"})
        .set_caption(f"Table 9: Per-emotion accuracy on seen vs unseen test images: {SEL_NAME}"))
save_csv(leak_df, "leakage_impact.csv")
save_csv(cls_leak, "leakage_per_class.csv")

# ----------------------------------------------------------------------------- Figure 15
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
x = np.arange(2)
w = 0.2
sel_metrics = [sel_test["accuracy"], sel_test_clean["accuracy"], metrics_test_seen[SEL_KEY]["accuracy"], sel_test_clean["accuracy"]]
ens_metrics = [metrics_test["ensemble"]["accuracy"], metrics_test_clean["ensemble"]["accuracy"],
               metrics_test_seen["ensemble"]["accuracy"], metrics_test_clean["ensemble"]["accuracy"]]
labels = [f"full test\n({len(y_test):,})", f"clean test\n({int(clean_mask.sum()):,})", f"seen images\n({int(seen_mask.sum())})", f"unseen images\n({int(clean_mask.sum()):,})"]
for j, (lab, col) in enumerate(zip(labels, [NAVY, TEAL, CORAL, "#8AB17D"])):
    vals = [sel_metrics[j], ens_metrics[j]]
    bars = axes[0].bar(x + (j - 1.5) * w, vals, width=w, color=col, label=lab.replace("\n", " "))
    for xi, v in zip(x + (j - 1.5) * w, vals):
        axes[0].text(xi, v + 0.006, f"{v*100:.1f}", ha="center", fontsize=7.2, color=NAVY)
axes[0].set_xticks(x, ["Selected single model", "2-model ensemble"])
axes[0].set_ylim(0, 0.86)
axes[0].set_ylabel("accuracy")
axes[0].set_title("(a) Leakage effect on accuracy")
axes[0].legend(fontsize=7.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
axes[0].grid(axis="x", visible=False)

xx = np.arange(len(C.CLASSES))
w2 = 0.38
axes[1].bar(xx - w2 / 2, cls_leak["acc_unseen"], width=w2, color=TEAL, label="unseen (clean test)")
axes[1].bar(xx + w2 / 2, cls_leak["acc_seen"].fillna(0), width=w2, color=CORAL, label="seen (exact copy in train)")
for i, row in cls_leak.iterrows():
    axes[1].text(i, 1.03, f"{int(row['n_seen'])}/{int(row['n_unseen'])}", ha="center", fontsize=6.6, color=GREY)
axes[1].set_xticks(xx, [c.capitalize() for c in C.CLASSES], fontsize=8.4)
axes[1].set_ylim(0, 1.26)
axes[1].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[1].set_ylabel("accuracy")
axes[1].set_title("(b) Per-emotion accuracy: seen vs unseen (n seen/unseen above)")
axes[1].legend(fontsize=7.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03))
axes[1].grid(axis="x", visible=False)
_leak_sel = {r["key"]: r for r in leak_rows}[SEL_KEY]
fig.suptitle(f"Copied test images score {_leak_sel['seen_minus_unseen_pp']:.1f} points higher; without them, accuracy is {_leak_sel['clean_test_acc']*100:.1f}% instead of {_leak_sel['full_test_acc']*100:.1f}%", fontsize=11.6, fontweight="bold", y=1.02)
fig.tight_layout()
savefig(fig, "fig_15_leakage_impact.png")

RESULTS["leakage"] = {
    "table": leak_df.to_dict(orient="records"),
    "per_class": cls_leak.to_dict(orient="records"),
    "selected_key": SEL_KEY,
    "note": "Clean test excludes the 491 test images whose exact MD5 duplicate is in the actual training split (542 duplicates exist in the full training pool; 51 landed in validation).",
}
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Seen and unseen images (Figure 15).** Grouped bars compare the same model on the copied and the other test images.

##### 2. What is/are the insight(s) found from the chart?

The CNN is <<gap>> points better on the 491 copied images (<<seen>> against <<clean>>). HOG shows a larger gap: <<hog_seen>> on the copied images against <<hog_clean>> on the rest, calculated from its full and clean scores. So the gap does not prove memorisation. The copied faces seem to be easier, and I cannot separate the two effects here. Without the copied images, accuracy falls from <<test>> to <<clean>>. All *disgust* faces that the model finds are among the copied images. It finds none of the 87 others.

##### 3. Will the gained insights help creating a positive business impact?

Yes. Quoting <<clean>> for new faces avoids promising more than the model showed on images it had not seen.
""")

    # ===================================================================== CHECKPOINTS
    code(r'''
# ----------------------------------------------------------------------------- save model checkpoints
def checkpoint_payload(model, arch, kind, image_size, best_epoch, val_m, tta):
    return {
        "arch": arch, "kind": kind, "image_size": int(image_size), "classes": list(C.CLASSES),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "best_epoch": int(best_epoch), "tta": list(tta), "seed": C.SEED,
        "val_accuracy": float(val_m["accuracy"]), "val_macro_f1": float(val_m["macro_f1"]),
        "author": C.AUTHOR, "date": C.DATE, "github": C.GITHUB_URL,
    }

ckpt_cnn = checkpoint_payload(cnn, "deepfer_cnn", "cnn", C.IMG_SIZE_NATIVE, res_cnn["best_epoch"], cnn_val_tta, ("id", "flip"))
ckpt_probe = checkpoint_payload(probe, "mobilenet_v3_small", "transfer", C.IMG_SIZE_TRANSFER, res_probe["best_epoch"], probe_val_tta, ("id", "flip"))
ckpt_mnet = checkpoint_payload(mnet, "mobilenet_v3_small", "transfer", C.IMG_SIZE_TRANSFER, res_mnet["best_epoch"], mnet_val_tta, ("id", "flip"))
torch.save(ckpt_cnn, MODELS / "deepfer_cnn.pt")
torch.save(ckpt_probe, MODELS / "mobilenet_probe.pt")
torch.save(ckpt_mnet, MODELS / "mobilenet_finetune.pt")
best_payload = ckpt_mnet if SEL_KEY == "mnet" else ckpt_cnn
torch.save(best_payload, MODELS / "best_model.pt")
print("Saved checkpoints:")
for p in sorted(MODELS.glob("*.pt")):
    print(f"  {p.name:24s} {p.stat().st_size/1e6:6.2f} MB")
print(f"best_model.pt = {SEL_NAME} (validation macro-F1 {sel_val['macro_f1']:.4f})")
''')

    # ===================================================================== ROBUSTNESS
    md(r"""
## 10. Robustness: lighting, noise, blur, resolution and compression

Real cameras do not always deliver clean images. I take a stratified sample of 2,000 test images (seed 42), damage them in six ways and score the selected model without retraining:

| Damage | Change |
|---|---|
| Dark | pixel values × 0.45 (mean brightness 129 → 58) |
| Bright | × 1.35 + 35, clipped at 255 |
| Gaussian noise | random values from N(0, 20) added on the 0–255 scale |
| Blur | 5×5 Gaussian blur, σ = 1.2 |
| Low resolution | reduced to 24×24 and enlarged to 48×48 again |
| JPEG compression | saved again at quality 12 |

Flip TTA is used as before. The results are compared with the undamaged sample. These are artificial changes to cropped faces, so a real camera could behave differently.
""")

    code(r'''
# ----------------------------------------------------------------------------- robustness subset + perturbations
rob_parts = []
for _, g in test.groupby("label"):
    rob_parts.append(g.sample(n=max(1, int(round(2000 * len(g) / len(test)))), random_state=C.SEED))
rob = pd.concat(rob_parts).sort_values(["label", "rel_path"]).reset_index(drop=True)
rob_imgs = [np.asarray(Image.open(p).convert("L")) for p in rob["abs_path"]]
rob_labels = rob["label_idx"].to_numpy()
print(f"Robustness subset: {len(rob):,} test images ({len(rob)/len(test)*100:.1f}% of test)")


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, imgs, labels, transform):
        self.imgs, self.labels, self.transform = imgs, labels, transform

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.imgs[i]).convert("RGB")), int(self.labels[i])


def predict_array_set(model, imgs, labels, kind, image_size, tta=("id", "flip"), batch_size=256):
    """Predict probabilities for in-memory grayscale arrays using the deployment TTA."""
    views = []
    for mode in tta:
        tf = D.build_transforms(kind, train=False, image_size=image_size) if mode == "id" else D.tta_view(kind, image_size=image_size, mode=mode)
        dl = torch.utils.data.DataLoader(ArrayDataset(imgs, labels, tf), batch_size=batch_size, shuffle=False)
        ps = []
        model.eval()
        with torch.no_grad():
            for xb, _ in dl:
                ps.append(torch.softmax(model(xb.to(DEVICE)), dim=1).cpu().numpy())
        views.append(np.concatenate(ps))
    return np.mean(views, axis=0)


def _noise(a, sigma=20.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(a.astype(np.float32) + rng.normal(0, sigma, a.shape), 0, 255).astype(np.uint8)


def _jpeg(a, quality=12):
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


perturbations = [
    ("clean", "No perturbation (baseline)", lambda a: a),
    ("dark", "Brightness ×0.45", lambda a: np.clip(a.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)),
    ("bright", "Brightness ×1.35 + 35", lambda a: np.clip(a.astype(np.float32) * 1.35 + 35, 0, 255).astype(np.uint8)),
    ("noise", "Additive Gaussian noise σ = 20", lambda a: _noise(a, 20.0, seed=C.SEED)),
    ("blur", "Gaussian blur 5×5, σ = 1.2", lambda a: cv2.GaussianBlur(a, (5, 5), 1.2)),
    ("lowres", "Downsample to 24×24, upsample to 48×48", lambda a: cv2.resize(cv2.resize(a, (24, 24), interpolation=cv2.INTER_AREA), (48, 48), interpolation=cv2.INTER_LINEAR)),
    ("jpeg", "JPEG quality 12", lambda a: _jpeg(a, 12)),
]

t0 = time.perf_counter()
rob_rows = []
base_acc = None
for name, desc, fn in perturbations:
    imgs_p = [fn(a) for a in rob_imgs]
    prob = predict_array_set(SEL_MODEL, imgs_p, rob_labels, SEL_KIND, SEL_SIZE, tta=("id", "flip"))
    m = E.compute_metrics(rob_labels, prob.argmax(1), prob)
    if base_acc is None:
        base_acc = m["accuracy"]
    rob_rows.append({
        "perturbation": name, "description": desc,
        "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
        "delta_accuracy_pp": (m["accuracy"] - base_acc) * 100,
        "delta_macro_f1_pp": (m["macro_f1"] - rob_rows[0]["macro_f1"]) * 100 if rob_rows else 0.0,
    })
    print(f"  {name:7s} acc {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}  ({desc})")
rob_df = pd.DataFrame(rob_rows)
print(f"Robustness evaluation took {time.perf_counter()-t0:.0f}s")
display(rob_df.style.format({"accuracy": "{:.4f}", "macro_f1": "{:.4f}", "weighted_f1": "{:.4f}",
                             "delta_accuracy_pp": "{:+.2f}", "delta_macro_f1_pp": "{:+.2f}"})
        .set_caption(f"Table 10: Robustness of {SEL_NAME} on a stratified 2,000-image test sample"))
save_csv(rob_df, "robustness.csv")

# ----------------------------------------------------------------------------- Figure 16
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))
order = rob_df["perturbation"].tolist()
cols = [NAVY] + [CORAL if d < -10 else AMBER if d < -4 else TEAL for d in rob_df["delta_accuracy_pp"][1:]]
axes[0].barh(range(len(rob_df))[::-1], rob_df["accuracy"] * 100, color=cols, height=0.62)
for i, (acc, d) in enumerate(zip(rob_df["accuracy"], rob_df["delta_accuracy_pp"])):
    axes[0].text(acc * 100 + 0.6, len(rob_df) - 1 - i, f"{acc*100:.1f}%  ({d:+.1f} pp)" if i > 0 else f"{acc*100:.1f}% (baseline)",
                 va="center", fontsize=8.0, color=NAVY)
axes[0].set_yticks(range(len(rob_df))[::-1], order)
_xmax = max(rob_df["accuracy"].max(), rob_df["macro_f1"].max()) * 100 + 17
axes[0].set_xlim(0, _xmax)
axes[0].set_xlabel("accuracy (%)")
axes[0].set_title("(a) Accuracy under perturbation")
axes[0].grid(axis="y", visible=False)

axes[1].barh(range(len(rob_df))[::-1], rob_df["macro_f1"] * 100, color=cols, height=0.62)
for i, (f1, d) in enumerate(zip(rob_df["macro_f1"], rob_df["delta_macro_f1_pp"])):
    axes[1].text(f1 * 100 + 0.6, len(rob_df) - 1 - i, f"{f1*100:.1f}%" if i == 0 else f"{f1*100:.1f}%  ({d:+.1f} pp)",
                 va="center", fontsize=8.0, color=NAVY)
axes[1].set_yticks(range(len(rob_df))[::-1], order)
axes[1].set_xlim(0, _xmax)
axes[1].set_xlabel("macro-F1 (%)")
axes[1].set_title("(b) Macro-F1 under perturbation")
axes[1].grid(axis="y", visible=False)
_w3 = [r["perturbation"] for r in sorted(rob_rows[1:], key=lambda r: r["delta_accuracy_pp"])[:3]]
_b2 = [r["perturbation"] for r in sorted(rob_rows[1:], key=lambda r: r["delta_accuracy_pp"])[-2:]]
fig.suptitle(f"Without retraining: {_w3[0]}, {_w3[1]} and {_w3[2]} hurt most; {_b2[0]} and {_b2[1]} are much better tolerated", fontsize=12.0, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_16_robustness.png")

RESULTS["robustness"] = {"subset_n": len(rob), "seed": C.SEED, "rows": rob_df.to_dict(orient="records")}
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Robustness (Figure 16).** Bars make it easy to rank the six kinds of damage by their cost.

##### 2. What is/are the insight(s) found from the chart?

Noise costs <<noise>> points of accuracy, blur <<blur>> and JPEG compression <<jpeg>>. Darker images cost <<dark>> points and brighter ones <<bright>>.

##### 3. Will the gained insights help creating a positive business impact?

Yes. They show which images to add to the training next, and they warn that a noisy camera in low light would make the current model unreliable.
""")

    # ===================================================================== GRAD-CAM
    md(r"""
## 11. Interpretability with Grad-CAM

Grad-CAM shows which part of an image raised the score of the predicted class most. It takes the feature maps of the last convolution layer, weights each one by the gradient of the class score, adds them up and keeps the positive part. Red marks the most important area.

I compute it for eight test images: four correct predictions (one each from *happy, neutral, surprise, sad*) and four errors with high confidence. The red area should be on the face and not on the hair, the background or the borders. The map starts as a 3×3 grid, so it can only show a broad region.
""")

    code(r'''
# ----------------------------------------------------------------------------- choose Grad-CAM examples
rng = np.random.default_rng(11)
correct_idx = np.where(sel_pred == y_test)[0]
error_idx = np.where(sel_pred != y_test)[0]

cam_examples = []
for cls in ["happy", "neutral", "surprise", "sad"]:
    i = C.CLASS_TO_IDX[cls]
    cand = correct_idx[y_test[correct_idx] == i]
    best = cand[np.argmax(sel_prob[cand].max(axis=1))]
    cam_examples.append(int(best))
for cls in ["fear", "sad", "angry", "disgust"]:
    i = C.CLASS_TO_IDX[cls]
    cand = error_idx[y_test[error_idx] == i]
    if len(cand):
        best = cand[np.argmax(sel_prob[cand].max(axis=1))]
        cam_examples.append(int(best))
cam_examples = list(dict.fromkeys(cam_examples))[:8]

cam_tf = D.build_transforms(SEL_KIND, train=False, image_size=SEL_SIZE)
fig, axes = plt.subplots(4, 4, figsize=(10.4, 10.8))
cam_rows = []
for k, i in enumerate(cam_examples):
    with Image.open(test["abs_path"].iloc[i]) as im:
        pil = im.convert("RGB")
    x = cam_tf(pil).unsqueeze(0).to(DEVICE)
    cam, probs = G.compute_gradcam(SEL_MODEL, x, arch=SEL_ARCH)
    overlay = G.overlay_cam(pil.resize((144, 144), Image.BICUBIC), cam, alpha=0.45)
    r, c = k // 2, (k % 2) * 2
    axes[r, c].imshow(pil.resize((144, 144), Image.BICUBIC))
    axes[r, c].set_title(f"true: {C.CLASSES[y_test[i]]} → pred: {C.CLASSES[sel_pred[i]]}\nconf {sel_prob[i].max():.2f} · {'correct' if sel_pred[i] == y_test[i] else 'ERROR'}",
                         fontsize=7.6, color=NAVY if sel_pred[i] == y_test[i] else CORAL)
    axes[r, c + 1].imshow(overlay)
    axes[r, c + 1].set_title("Grad-CAM overlay", fontsize=8.2, color=GREY)
    for ax in (axes[r, c], axes[r, c + 1]):
        ax.axis("off")
    cam_rows.append({"rel_path": test["rel_path"].iloc[i], "true": C.CLASSES[y_test[i]], "pred": C.CLASSES[sel_pred[i]],
                     "confidence": float(sel_prob[i].max()), "correct": bool(sel_pred[i] == y_test[i])})
fig.suptitle(f"Grad-CAM, where {SEL_NAME} looks: mainly the nose and mouth area, for correct (top) and wrong (bottom) predictions", fontsize=11.4, fontweight="bold", y=0.995)
fig.tight_layout(w_pad=0.4, h_pad=0.9)
savefig(fig, "fig_17_gradcam.png")
save_csv(pd.DataFrame(cam_rows), "gradcam_examples.csv")
RESULTS["gradcam"] = cam_rows
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Grad-CAM (Figure 17).** A heat map over the face shows which area raised the predicted score most.

##### 2. What is/are the insight(s) found from the chart?

In these eight examples the red area covers mainly the nose and mouth. Eyes and eyebrows are mostly outside it, and the background stays blue. The maps of wrong predictions look much like those of correct ones.

##### 3. Will the gained insights help creating a positive business impact?

Partly. The model uses the face and not the scene around it. But a sensible map does not mean a correct answer, so it cannot be used to approve single predictions.
""")

    # ===================================================================== DEMO / REAL-TIME
    md(r"""
## 12. Real-time inference: face detection, application demo and latency

FER2013 images are already cropped to the face. In a real photo or webcam frame the face can be anywhere, small or at an angle. The pipeline has three stages:

1. **Find the face.** OpenCV's Haar cascade for frontal faces is included with OpenCV and is fast on a CPU. It is an old method that misses faces in profile and sometimes marks something that is not a face.
2. **Crop and prepare.** Each face is cut out as a square with an 18% margin and gets the same resizing and normalisation as the validation images.
3. **Classify.** The selected model scores the face with flip TTA.

I test it on two images:

- `data/demo/astronaut.png` is a public-domain NASA portrait of Eileen Collins (512×512, from the scikit-image sample data).
- The second scene is artificial. Three FER2013 test faces (happy, angry, surprise) are pasted on a 640×360 background. The *happy* and *surprise* faces are read correctly, and the *angry* face is read as *sad* with low confidence (<<angry_conf>>). Performance on real group photos, faces in profile and covered faces is unknown.

The same class, `EmotionRecognizer`, is used by three programs:

- `scripts/predict_example.py` predicts one image or a folder from the command line.
- `scripts/serve_demo.py` starts a local web page with an upload form at `http://127.0.0.1:7861/`.
- `scripts/realtime_webcam.py` reads a webcam. I have not run it, because it needs a camera.

The benchmark below times each stage on the RTX 5060 and on 8 CPU threads. The two totals are close because the face detector runs on the CPU in both cases and takes about <<det_ms>> ms, while one model pass takes about 1 ms or less. The GPU helps when many faces are scored in one batch.
""")

    code(r'''
# ----------------------------------------------------------------------------- recognizer from the saved checkpoint
rec = I.EmotionRecognizer.from_checkpoint(MODELS / "best_model.pt", device=DEVICE)
print(f"Loaded {MODELS / 'best_model.pt'} -> arch={rec.arch}, kind={rec.kind}, size={rec.image_size}, tta={rec.tta}")


def draw_boxes(img_rgb, boxes_labels):
    """Draw detection boxes and labels on an RGB image (returns a new uint8 array)."""
    out = np.ascontiguousarray(img_rgb.copy())
    for (x, y, w, h), label in boxes_labels:
        cv2.rectangle(out, (x, y), (x + w, y + h), (42, 157, 143), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        y0 = max(0, y - th - 10)
        cv2.rectangle(out, (x, y0), (x + tw + 10, y0 + th + 10), (27, 42, 65), -1)
        cv2.putText(out, label, (x + 5, y0 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# 1) real photo: astronaut portrait
astro_path = ROOT / "data" / "demo" / "astronaut.png"
astro = Image.open(astro_path).convert("RGB")
astro_res = rec.predict_path(astro_path, detect_face=True)
print(f"Astronaut: detected={astro_res['face_detected']} box={astro_res['face_box']} -> {astro_res['emotion']} ({astro_res['confidence']:.2f})")
astro_ann = draw_boxes(np.asarray(astro), [(astro_res["face_box"], f"{astro_res['emotion']} {astro_res['confidence']:.2f}")])
Image.fromarray(astro_ann).save(ROOT / "data" / "demo" / "astronaut_predicted.png")

# 2) synthetic multi-face scene from three FER2013 test images
picks = [("happy", "10074.jpg"), ("angry", "10052.jpg"), ("surprise", "10056.jpg")]
canvas = np.full((360, 640, 3), 205, dtype=np.uint8)
for y in range(360):
    canvas[y, :, :] = np.clip(212 - y * 0.12, 0, 255).astype(np.uint8)
for (cls, fn), (px, py) in zip(picks, [(45, 95), (245, 85), (445, 100)]):
    face = Image.open(ROOT / "data" / "fer2013" / "validation" / cls / fn).convert("RGB").resize((150, 150), Image.BICUBIC)
    canvas[py:py + 150, px:px + 150] = np.asarray(face)
scene_path = ROOT / "data" / "demo" / "group_scene_synthetic.png"
Image.fromarray(canvas).save(scene_path)
group_res = rec.predict_path(scene_path, detect_face=True, include_faces=True)
print(f"Group scene: {group_res['n_faces']} face(s) detected")
for f in group_res["faces"]:
    print(f"  box {f['face_box']} -> {f['emotion']} ({f['confidence']:.2f})")
group_ann = draw_boxes(canvas, [(f["face_box"], f"{f['emotion']} {f['confidence']:.2f}") for f in group_res["faces"]])
Image.fromarray(group_ann).save(ROOT / "data" / "demo" / "group_scene_predicted.png")

# 3) export four correctly classified FER crops as CLI demo inputs
import shutil
sample_dir = ROOT / "data" / "demo" / "sample_crops"
sample_dir.mkdir(parents=True, exist_ok=True)
sample_rows = []
for cls in ["happy", "neutral", "surprise", "sad"]:
    i = C.CLASS_TO_IDX[cls]
    cand = correct_idx[y_test[correct_idx] == i]
    best = int(cand[np.argmax(sel_prob[cand].max(axis=1))])
    src = ROOT / test["rel_path"].iloc[best]
    dst = sample_dir / f"{cls}_{src.stem}.jpg"
    shutil.copy(src, dst)
    sample_rows.append({"file": dst.relative_to(ROOT).as_posix(), "true": cls, "pred": C.CLASSES[sel_pred[best]], "confidence": float(sel_prob[best].max())})
sample_df = pd.DataFrame(sample_rows)
save_csv(sample_df, "demo_samples.csv")

# 4) figure: astronaut and synthetic group scene
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})
axes[0].imshow(astro_ann)
axes[0].set_title(f"Real photo (NASA portrait, 512×512)\n1 face detected → {astro_res['emotion']} ({astro_res['confidence']:.2f})", fontsize=9.5)
axes[0].axis("off")
axes[1].imshow(group_ann)
axes[1].set_title(f"Synthetic 3-face scene (FER2013 crops on a canvas)\n{group_res['n_faces']} faces detected → " +
                  ", ".join(f"{f['emotion']} ({f['confidence']:.2f})" for f in group_res["faces"]), fontsize=9.0)
axes[1].axis("off")
fig.suptitle("Detect → crop → classify: the same pipeline runs on natural photos and multi-face scenes", fontsize=12.4, fontweight="bold", y=1.02)
fig.tight_layout()
savefig(fig, "fig_18_pipeline_demo.png")

demo_faces = pd.DataFrame([
    {"scene": "astronaut", "face": 1, "box": str(astro_res["face_box"]), "prediction": astro_res["emotion"],
     "confidence": astro_res["confidence"], "second": astro_res["second_emotion"], "second_conf": astro_res["second_confidence"]},
] + [
    {"scene": "synthetic_group", "face": k + 1, "box": str(f["face_box"]), "prediction": f["emotion"],
     "confidence": f["confidence"], "second": sorted(f["probabilities"].items(), key=lambda kv: -kv[1])[1][0],
     "second_conf": sorted(f["probabilities"].items(), key=lambda kv: -kv[1])[1][1]}
    for k, f in enumerate(group_res["faces"])
])
display(demo_faces.style.format({"confidence": "{:.3f}", "second_conf": "{:.3f}"}).set_caption("Table 11: Demo pipeline predictions"))
display(sample_df.style.format({"confidence": "{:.3f}"}).set_caption("Table 12: Exported demo crops (correctly classified test images)"))

RESULTS["demo"] = {
    "astronaut": {"path": astro_path.relative_to(ROOT).as_posix(), "emotion": astro_res["emotion"],
                  "confidence": astro_res["confidence"], "second": astro_res["second_emotion"],
                  "second_confidence": astro_res["second_confidence"], "face_box": list(astro_res["face_box"]),
                  "face_detected": bool(astro_res["face_detected"]),
                  "probabilities": astro_res["probabilities"]},
    "group": {"path": scene_path.relative_to(ROOT).as_posix(), "n_faces": group_res["n_faces"],
              "faces": [{"emotion": f["emotion"], "confidence": f["confidence"], "face_box": list(f["face_box"]),
                         "probabilities": f["probabilities"]} for f in group_res["faces"]],
              "note": "Synthetic composition of three FER2013 test faces on a canvas; pipeline verification only."},
    "samples": sample_rows,
}
''')

    code(r'''
# ----------------------------------------------------------------------------- latency benchmark (GPU and CPU)
t0 = time.perf_counter()
rows_gpu = I.benchmark_latency(rec, astro_path, runs=40, warmup=8, batch_sizes=(1, 8, 32), detect_face=True)
print(f"GPU benchmark done in {time.perf_counter()-t0:.0f}s")

t0 = time.perf_counter()
rec_cpu = I.EmotionRecognizer.from_checkpoint(MODELS / "best_model.pt", device="cpu")
torch.set_num_threads(8)
rows_cpu = I.benchmark_latency(rec_cpu, astro_path, runs=20, warmup=5, batch_sizes=(1, 8, 32), detect_face=True)
print(f"CPU benchmark done in {time.perf_counter()-t0:.0f}s (8 threads)")

lat = pd.concat([pd.DataFrame(rows_gpu).assign(device="GPU (RTX 5060)"), pd.DataFrame(rows_cpu).assign(device="CPU (8 threads)")], ignore_index=True)
lat = lat[["device", "stage", "batch", "median_ms", "p95_ms", "mean_ms", "throughput_per_s", "per_image_ms", "faces_found"]]
display(lat.style.format({"median_ms": "{:.1f}", "p95_ms": "{:.1f}", "mean_ms": "{:.1f}", "throughput_per_s": "{:.0f}", "per_image_ms": "{:.2f}", "faces_found": "{:.0f}"}, na_rep="-")
        .set_caption(f"Table 13: Latency and throughput of the real-time pipeline ({SEL_NAME}, flip TTA)"))
save_csv(lat, "latency.csv")

e2e_gpu = float(lat[(lat["device"].str.startswith("GPU")) & (lat["stage"].str.startswith("end-to-end"))]["median_ms"].iloc[0])
e2e_cpu = float(lat[(lat["device"].str.startswith("CPU")) & (lat["stage"].str.startswith("end-to-end"))]["median_ms"].iloc[0])
model_gpu_b1 = float(lat[(lat["device"].str.startswith("GPU")) & (lat["stage"] == "model forward (batch=1)")]["median_ms"].iloc[0])
model_cpu_b1 = float(lat[(lat["device"].str.startswith("CPU")) & (lat["stage"] == "model forward (batch=1)")]["median_ms"].iloc[0])
det_gpu = float(lat[(lat["device"].str.startswith("GPU")) & (lat["stage"].str.startswith("face detection"))]["median_ms"].iloc[0])
det_cpu = float(lat[(lat["device"].str.startswith("CPU")) & (lat["stage"].str.startswith("face detection"))]["median_ms"].iloc[0])
print(f"End-to-end (detect + crop + TTA predict): GPU median {e2e_gpu:.1f} ms ({1000/e2e_gpu:.0f} FPS) · CPU median {e2e_cpu:.1f} ms ({1000/e2e_cpu:.1f} FPS)")
print(f"Model forward batch=1: GPU {model_gpu_b1:.2f} ms · CPU {model_cpu_b1:.1f} ms")
print(f"Face detection 512×512: GPU-host {det_gpu:.1f} ms · CPU {det_cpu:.1f} ms")

# ----------------------------------------------------------------------------- Figure 19
fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.1, 1]})
g = lat[lat["device"].str.startswith("GPU") & (lat["batch"] == 1)].copy()
g["short"] = g["stage"].str.replace(" (batch=1)", "", regex=False).str.replace("end-to-end predict_pil (detect + TTA)", "end-to-end (detect + TTA)", regex=False)
order = ["preprocess (PIL -> tensor)", "face detection (Haar cascade)", "model forward", "end-to-end (detect + TTA)"]
g = g[g["short"].isin(order)].set_index("short").reindex([o for o in order if o in g["short"].values]).reset_index()
colors_g = [GREY, AMBER, TEAL, NAVY]
axes[0].barh(range(len(g))[::-1], g["median_ms"], color=colors_g[:len(g)], height=0.58)
for i, (med, p95) in enumerate(zip(g["median_ms"], g["p95_ms"])):
    axes[0].text(med + max(g["median_ms"]) * 0.02, len(g) - 1 - i, f"{med:.1f} ms (p95 {p95:.1f})", va="center", fontsize=8.2, color=NAVY)
axes[0].set_yticks(range(len(g))[::-1], g["short"], fontsize=8.6)
axes[0].set_xlim(0, max(g["median_ms"]) * 2.5)
axes[0].set_xlabel("median latency (ms)")
axes[0].set_title("(a) GPU stage latencies (512×512 photo, batch 1)")
axes[0].grid(axis="y", visible=False)

for dev, col, mk in [("GPU (RTX 5060)", TEAL, "o"), ("CPU (8 threads)", CORAL, "s")]:
    sub = lat[(lat["device"] == dev) & (lat["stage"].str.startswith("model forward"))].sort_values("batch")
    axes[1].plot(sub["batch"], sub["per_image_ms"], marker=mk, color=col, lw=2, label=dev)
    for _, r in sub.iterrows():
        axes[1].annotate(f"{r['per_image_ms']:.2f} ms", (r["batch"], r["per_image_ms"]), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=7.4, color=col)
axes[1].set_xscale("log", base=2)
axes[1].set_yscale("log")
axes[1].set_xticks([1, 8, 32], ["1", "8", "32"])
axes[1].set_xlabel("batch size (faces per forward pass)")
axes[1].set_ylabel("ms per image (log scale)")
axes[1].set_title("(b) Model throughput: batching amortises GPU launch overhead")
axes[1].legend(fontsize=8.2)
fig.suptitle(f"Real-time feasibility: {1000/e2e_gpu:.0f} FPS end-to-end on GPU, {1000/e2e_cpu:.1f} FPS on CPU (single face, flip TTA)", fontsize=12.2, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_19_latency.png")

RESULTS["latency"] = {
    "rows": lat.to_dict(orient="records"),
    "gpu_e2e_ms": e2e_gpu, "cpu_e2e_ms": e2e_cpu,
    "gpu_fps": 1000.0 / e2e_gpu, "cpu_fps": 1000.0 / e2e_cpu,
    "gpu_model_b1_ms": model_gpu_b1, "cpu_model_b1_ms": model_cpu_b1,
    "gpu_detect_ms": det_gpu, "cpu_detect_ms": det_cpu,
    "note": "Measured on a desktop PC with other programs open; CPU benchmark uses 8 intra-op threads. Indicative, not a hardware guarantee.",
}
''')

    # ===================================================================== TTA / ENSEMBLE
    md(r"""
### 12.1 TTA and ensemble summary

The table and figure show what flip TTA and the ensemble change on validation, on the full test and on the clean test. The trained weights are the same in all rows. TTA needs two forward passes per face and the ensemble four. On validation the CNN's <<tta_val>>, so the effect of flip TTA is small. I kept it because the rule was fixed in advance.
""")

    code(r'''
tta_rows = []
def _m(y, prob):
    return E.compute_metrics(y, prob.argmax(1), prob)

row_defs = [
    ("DeepFER-CNN: no TTA", cnn_val["views"]["id"], cnn_val["y_true"], test_runs["cnn"]["views"]["id"], y_test),
    ("DeepFER-CNN: flip TTA", cnn_val["prob"], cnn_val["y_true"], test_runs["cnn"]["prob"], y_test),
    ("MobileNetV3-Small: no TTA", mnet_val["views"]["id"], mnet_val["y_true"], test_runs["mnet"]["views"]["id"], y_test),
    ("MobileNetV3-Small: flip TTA", mnet_val["prob"], mnet_val["y_true"], test_runs["mnet"]["prob"], y_test),
    ("Ensemble (CNN + MobileNet): TTA", ens_val_prob, y_val, test_runs["ensemble"]["prob"], y_test),
]
for name, vp, vy, tp, ty in row_defs:
    mv, mt = _m(vy, vp), _m(ty, tp)
    mtc = _m(ty[clean_mask], tp[clean_mask])
    tta_rows.append({"config": name, "val_acc": mv["accuracy"], "val_macro_f1": mv["macro_f1"],
                     "test_acc": mt["accuracy"], "test_macro_f1": mt["macro_f1"],
                     "clean_acc": mtc["accuracy"], "clean_macro_f1": mtc["macro_f1"]})
tta_df = pd.DataFrame(tta_rows)
display(tta_df.style.format({c: "{:.4f}" for c in tta_df.columns if c != "config"})
        .set_caption("Table 14: Test-time augmentation and ensemble gains (validation, full test, clean test)"))
save_csv(tta_df, "tta_ensemble.csv")

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))
x = np.arange(len(tta_df))
w = 0.38
axes[0].bar(x - w / 2, tta_df["test_acc"], width=w, color=NAVY, label="full test")
axes[0].bar(x + w / 2, tta_df["clean_acc"], width=w, color=TEAL, label="clean test")
for i, (a, b) in enumerate(zip(tta_df["test_acc"], tta_df["clean_acc"])):
    axes[0].text(i - w / 2, a + 0.008, f"{a*100:.1f}", ha="center", fontsize=7.2, color=NAVY)
    axes[0].text(i + w / 2, b + 0.008, f"{b*100:.1f}", ha="center", fontsize=7.2, color="#1F6F66")
axes[0].set_xticks(x, ["CNN\nno TTA", "CNN\nTTA", "MobileNet\nno TTA", "MobileNet\nTTA", "Ensemble\nTTA"], fontsize=8.2)
axes[0].set_ylim(0, 0.82)
axes[0].set_ylabel("accuracy")
axes[0].set_title("(a) Accuracy: TTA and ensemble")
axes[0].legend(fontsize=8.2, loc="upper left", ncol=2)
axes[0].grid(axis="x", visible=False)

axes[1].bar(x - w / 2, tta_df["test_macro_f1"], width=w, color=NAVY, label="full test")
axes[1].bar(x + w / 2, tta_df["clean_macro_f1"], width=w, color=TEAL, label="clean test")
for i, (a, b) in enumerate(zip(tta_df["test_macro_f1"], tta_df["clean_macro_f1"])):
    axes[1].text(i - w / 2, a + 0.008, f"{a:.3f}", ha="center", fontsize=6.8, color=NAVY)
    axes[1].text(i + w / 2, b + 0.008, f"{b:.3f}", ha="center", fontsize=6.8, color="#1F6F66")
axes[1].set_xticks(x, ["CNN\nno TTA", "CNN\nTTA", "MobileNet\nno TTA", "MobileNet\nTTA", "Ensemble\nTTA"], fontsize=8.2)
axes[1].set_ylim(0, 0.82)
axes[1].set_ylabel("macro-F1")
axes[1].set_title("(b) Macro-F1: TTA and ensemble")
axes[1].legend(fontsize=8.2, loc="upper left", ncol=2)
axes[1].grid(axis="x", visible=False)
_tm = {r["config"]: r for r in tta_rows}
_ens_better = _tm["Ensemble (CNN + MobileNet): TTA"]["test_acc"] > max(_tm["DeepFER-CNN: flip TTA"]["test_acc"], _tm["MobileNetV3-Small: flip TTA"]["test_acc"])
_gain = {k: (_tm[f"{k}: flip TTA"]["test_acc"] - _tm[f"{k}: no TTA"]["test_acc"]) * 100 for k in ("DeepFER-CNN", "MobileNetV3-Small")}
fig.suptitle(f"Flip TTA changes test accuracy by {_gain['DeepFER-CNN']:+.1f} (CNN) and {_gain['MobileNetV3-Small']:+.1f} (MobileNet) points; " + ("the ensemble adds a little more" if _ens_better else f"the ensemble ({_tm['Ensemble (CNN + MobileNet): TTA']['test_acc']*100:.1f}%) does not beat the best single model and is not selected"), fontsize=12.2, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_20_tta_ensemble.png")

RESULTS["tta_ensemble"] = tta_df.to_dict(orient="records")
''')

    # ===================================================================== LIMITATIONS
    md(r"""
## 13. Limitations, ethics and future work

**Limitations**

- FER2013 is a small set of 48×48 web images with some wrong labels. The accuracy is an estimate on this data and may be different on real camera images.
- 7.67% of the test images have an exact copy in the training pool, mostly *surprise* and *disgust*. The clean-test score in Section 9 is the one to use for new faces. 51 clean-test images have a copy in the validation split, and near-duplicates may remain.
- A small CNN trained on about 25,000 images is not state of the art. Published results on the original FER2013 split go up to the low or mid 70s with large ensembles, face alignment and extra data.
- The model predicts a posed expression and not an emotion. Culture, situation, age and personal habits all change what a face means.
- FER2013 has no labels for age, gender, ethnicity or identity. The model may work better for some groups than for others, and I cannot measure that with this data.
- The Haar cascade finds frontal faces only. With looser settings it drew a second box on the astronaut photo. A newer detector such as YuNet, RetinaFace or MediaPipe could replace it.
- The robustness test uses artificial damage on cropped faces. Real light, motion and backgrounds are harder. Attacks designed to fool the model were not tested.
- The confidence values are well calibrated on this test set, and predictions with high confidence are slightly <<high_dir>>. Another population would need its own check.
- The reported results come from one run with seed 42, without cross-validation. The bootstrap intervals do not include the variation between training runs.
- Training was short (15 epochs for the CNN, 6 for MobileNet), and both were still improving at the last epoch. At the logged pace, 60 epochs would take about <<cnn60>> minutes for the CNN and <<ft60>> minutes for MobileNet. I would try this first.
- The web page is a local demo without a login. It was not deployed to real users and no user feedback was collected, so that part of the brief is still open.

**Conditions for any real use.** People have to know and agree that their face is analysed. The output is not used for decisions about them, for example in hiring, credit, policing, education or health. Images are not stored by default. Users are told that the result is an estimate and can opt out. The model is tested on the people it will be used for. In many cases it is better to ask people how they feel than to guess from a photo.

**Future work**

1. Train the CNN and MobileNet for longer, and with several seeds.
2. Add noise, blur and JPEG compression to the augmentation, and test on real webcam images with a newer face detector.
3. Test on other datasets such as AffectNet or RAF-DB, collect more *disgust* images and correct wrong labels.
4. Align the face before classification, and try a class-balanced or focal loss for *disgust* and *fear*.
5. Reject images without a face, and answer "not sure" below a confidence threshold.
6. Export the model to ONNX for small devices, and add a login and monitoring before any deployment.
""")

    # ===================================================================== ARTIFACTS & SUMMARY
    code(r'''
# ----------------------------------------------------------------------------- model card (metadata)
def jsonable_metric(m):
    return {k: v for k, v in m.items() if isinstance(v, (int, float, str, bool))}

metadata = {
    "model_name": f"DeepFER: {SEL_NAME}",
    "version": "1.0.0",
    "task": "7-class facial emotion recognition from 48x48 grayscale face crops",
    "classes": C.CLASSES,
    "architecture": {"arch": SEL_ARCH, "kind": SEL_KIND, "image_size": int(SEL_SIZE),
                     "params_total": int(M.count_parameters(SEL_MODEL)), "params_trainable": int(M.count_parameters(SEL_MODEL, True)),
                     "tta": ["id", "flip"], "best_epoch": int({"cnn": res_cnn["best_epoch"], "mnet": res_mnet["best_epoch"]}[SEL_KEY])},
    "preprocessing": {"grayscale": True, "resize": int(SEL_SIZE), "channels": 1 if SEL_KIND == "cnn" else 3,
                      "normalisation": "[-1,1] (mean=std=0.5)" if SEL_KIND == "cnn" else "ImageNet mean/std",
                      "train_augmentation": "flip, affine +-10deg/8%/scale 0.92-1.08, brightness/contrast 0.25, random erasing 0.2"},
    "training": {"dataset": "FER2013 (course Google Drive, accessed 2026-12-21)",
                 "train_images": len(train), "val_images": len(val), "test_images": len(test),
                 "seed": C.SEED, "batch_size": BATCH, "epochs": int(EPOCHS_CNN if SEL_KEY == "cnn" else EPOCHS_MNET),
                 "optimizer": "AdamW", "label_smoothing": 0.05,
                 "selection_metric": "validation macro-F1 (with flip TTA)",
                 "loss": "cross-entropy (unweighted)"},
    "metrics": {
        "validation": jsonable_metric(sel_val),
        "test_full": jsonable_metric(sel_test),
        "test_clean": jsonable_metric(sel_test_clean),
        "seen_vs_unseen": {"seen_n": int(seen_mask.sum()), "unseen_n": int(clean_mask.sum()),
                           "seen_acc": float(metrics_test_seen[SEL_KEY]["accuracy"]),
                           "unseen_acc": float(sel_test_clean["accuracy"])},
        "ensemble_test": jsonable_metric(metrics_test["ensemble"]),
        "ensemble_clean_test": jsonable_metric(metrics_test_clean["ensemble"]),
        "confidence_intervals_95": {"accuracy": [acc_ci[1], acc_ci[2]], "macro_f1": [f1_ci[1], f1_ci[2]]},
    },
    "environment": RUNTIME,
    "files": {
        "best_model": "models/best_model.pt",
        "deepfer_cnn": "models/deepfer_cnn.pt",
        "mobilenet_finetune": "models/mobilenet_finetune.pt",
        "mobilenet_probe": "models/mobilenet_probe.pt",
        "results": "models/results.json",
        "test_predictions": "models/test_predictions.csv",
        "face_detector": "OpenCV 4.11 Haar cascade (haarcascade_frontalface_default.xml, bundled)",
        "inference": "src/deepfer/infer.py · scripts/predict_example.py · scripts/serve_demo.py",
    },
    "intended_use": "Educational capstone and research baseline for 7-class facial-expression classification on FER2013-style 48x48 face crops; local demo and real-time prototype.",
    "out_of_scope": ["clinical or mental-health diagnosis", "emotion-based decisions about people (hiring, credit, policing, education)", "surveillance or identity recognition", "production deployment without further validation and governance"],
    "limitations": [
        "FER2013 is small, noisy and web-scraped; labels are crowd-sourced and contain errors.",
        "7.67% of the official test images have an exact duplicate in the training pool; full-test accuracy is inflated relative to the clean-test estimate.",
        "No demographic labels: fairness across age, gender and ethnicity is unmeasured.",
        "Predictions are estimates of posed facial expression, not measurements of internal emotional state.",
        "Haar-cascade face detection handles frontal faces only and can produce false positives.",
        "Robustness is assessed with synthetic perturbations on cropped faces only; real-world conditions are harder.",
        "Single training run per architecture (seed 42); no multi-seed or cross-validated variance estimate.",
    ],
    "ethics": "Consent, disclosure, no automated decisions about people, no image retention by default, local/on-device processing where possible, disaggregated evaluation before any deployment.",
    "author": C.AUTHOR, "date": C.DATE, "github": C.GITHUB_URL, "video": C.VIDEO_PLACEHOLDER,
    "dataset": {"source": "AlmaBetter Module 11 project brief (Project ID 99), Google Drive file 1WxFwPgUTPHAIgXHVuPntH9pXQGiKda6F; public FER2013 (Goodfellow et al., 2013; Kaggle)",
                "access_date": "2026-12-21", "files": 35887, "classes": 7, "image_size": "48x48 grayscale JPEG"},
}
(MODELS / "model_metadata.json").write_text(json.dumps(to_jsonable(metadata), indent=2), encoding="utf-8")

# ----------------------------------------------------------------------------- test predictions CSV
pred_df = pd.DataFrame({
    "rel_path": test["rel_path"].to_numpy(),
    "true": [C.CLASSES[i] for i in y_test],
    "pred": [C.CLASSES[i] for i in sel_pred],
    "confidence": sel_prob.max(axis=1),
    "correct": sel_pred == y_test,
    "seen_in_train": test["seen_in_train"].to_numpy(),
    "ensemble_pred": [C.CLASSES[i] for i in test_runs["ensemble"]["prob"].argmax(1)],
    "ensemble_correct": test_runs["ensemble"]["prob"].argmax(1) == y_test,
})
for i, c in enumerate(C.CLASSES):
    pred_df[f"p_{c}"] = sel_prob[:, i]
pred_df.to_csv(MODELS / "test_predictions.csv", index=False)
print(f"Wrote models/test_predictions.csv ({len(pred_df):,} rows) and models/model_metadata.json")

# ----------------------------------------------------------------------------- final results.json
RESULTS["meta"]["notebook_finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
RESULTS["meta"]["notebook_seconds"] = round(time.time() - NOTEBOOK_START, 1)
RESULTS["meta"]["figures"] = list(FIGURES)
RESULTS["headline"] = {
    "selected": SEL_NAME, "test_accuracy": sel_test["accuracy"], "test_macro_f1": sel_test["macro_f1"],
    "test_weighted_f1": sel_test["weighted_f1"], "clean_test_accuracy": sel_test_clean["accuracy"],
    "clean_test_macro_f1": sel_test_clean["macro_f1"], "ensemble_test_accuracy": metrics_test["ensemble"]["accuracy"],
    "ensemble_test_macro_f1": metrics_test["ensemble"]["macro_f1"],
    "majority_test_accuracy": maj_test["accuracy"], "hog_test_accuracy": hog_test["accuracy"],
    "cnn_test_accuracy": metrics_test["cnn"]["accuracy"],
    "test_n": int(len(y_test)), "clean_n": int(clean_mask.sum()), "seen_n": int(seen_mask.sum()),
    "ece": sel_test["ece"], "test_accuracy_ci": [acc_ci[1], acc_ci[2]], "test_macro_f1_ci": [f1_ci[1], f1_ci[2]],
    "gpu_e2e_ms": e2e_gpu, "gpu_fps": 1000.0 / e2e_gpu, "cpu_e2e_ms": e2e_cpu, "cpu_fps": 1000.0 / e2e_cpu,
    "robustness_worst": {r["perturbation"]: r["delta_accuracy_pp"] for r in rob_rows[1:]},
    "leakage_seen_minus_unseen_pp": float({r["key"]: r for r in leak_rows}[SEL_KEY]["seen_minus_unseen_pp"]),
}
(MODELS / "results.json").write_text(json.dumps(to_jsonable(RESULTS), indent=2), encoding="utf-8")
(RES / "results.json").write_text(json.dumps(to_jsonable(RESULTS), indent=2), encoding="utf-8")
print(f"Wrote models/results.json ({len(json.dumps(to_jsonable(RESULTS)))/1024:.0f} KB)")

# ----------------------------------------------------------------------------- artifact check
expected = [
    "fig_01_class_distribution.png", "fig_02_sample_grid.png", "fig_03_brightness_contrast.png",
    "fig_04_duplicates_leakage.png", "fig_05_augmentation_gallery.png", "fig_06_hog_confusion.png",
    "fig_07_cnn_curves.png", "fig_08_cnn_aug_ablation.png", "fig_09_transfer_curves.png",
    "fig_10_model_comparison.png", "fig_11_confusion_matrix.png", "fig_12_per_class_metrics.png",
    "fig_13_calibration.png", "fig_14_misclassified_grid.png", "fig_15_leakage_impact.png",
    "fig_16_robustness.png", "fig_17_gradcam.png", "fig_18_pipeline_demo.png", "fig_19_latency.png",
    "fig_20_tta_ensemble.png",
]
missing = [f for f in expected if not (FIG / f).exists()]
assert not missing, f"Missing figures: {missing}"
for f in ["best_model.pt", "deepfer_cnn.pt", "mobilenet_finetune.pt", "mobilenet_probe.pt", "results.json", "model_metadata.json", "test_predictions.csv"]:
    assert (MODELS / f).exists(), f"Missing model artifact: {f}"
print(f"All {len(expected)} figures and model artifacts are present.")
''')

    md(r"""
# **Conclusion**

- The CNN trained from scratch is the selected model. It reaches <<test>> accuracy on the test set and <<clean>> on test images without a copy in the training split. Always answering *happy* gives <<majority>>, and HOG with a linear model <<hog>>.
- It recognises *happy* and *surprise* well, *fear* poorly and new *disgust* faces not at all. It should be used with a confidence threshold, and not for decisions about people.
- One photo with one face takes <<gpu_ms>> ms on the GPU and <<cpu_ms>> ms on the CPU, from detection to answer, on this machine.
- Image noise is the largest weakness. Longer training, noise augmentation and better labels are the next steps.
- The local web page was tested. The webcam script was not run, and the system was not deployed to users.

The next cell prints a summary from the stored results.
""")

    code(r'''
# ----------------------------------------------------------------------------- printed summary
H = RESULTS["headline"]
_comp = {r["model"]: r for r in RESULTS["models"]["comparison"]}
mnet_acc = _comp["MobileNetV3-Small, fine-tuned"]["test_acc"]
probe_acc = _comp["MobileNetV3-Small, linear probe"]["test_acc"]
_hi_cal = cal[cal["mean_confidence"] >= 0.7]
_cal_dir = "under-confident" if _hi_cal["accuracy"].mean() > _hi_cal["mean_confidence"].mean() else "over-confident"
_cal_quality = "well calibrated" if H["ece"] <= 0.03 else "moderately calibrated"
summary = f"""
## 14. Summary of results

| Question | Answer |
|---|---|
| Selected model | {H['selected']} (selected by validation macro-F1, seed 42) |
| Test accuracy (7,066 images) | {H['test_accuracy']*100:.2f}% (95% interval {H['test_accuracy_ci'][0]*100:.2f} to {H['test_accuracy_ci'][1]*100:.2f}%) |
| Test macro-F1 and weighted-F1 | {H['test_macro_f1']:.4f} and {H['test_weighted_f1']:.4f} |
| Clean test (6,575 images without a training copy) | {H['clean_test_accuracy']*100:.2f}% accuracy, macro-F1 {H['clean_test_macro_f1']:.4f} |
| Seen and unseen test images | {H['seen_n']} seen, {H['clean_n']:,} unseen, accuracy gap {H['leakage_seen_minus_unseen_pp']:+.1f} pp |
| Majority / HOG / DeepFER-CNN / ensemble | {H['majority_test_accuracy']*100:.1f}% / {H['hog_test_accuracy']*100:.1f}% / {H['cnn_test_accuracy']*100:.1f}% / {H['ensemble_test_accuracy']*100:.1f}% |
| Calibration | ECE {H['ece']:.3f}, {_cal_quality}, slightly {_cal_dir} at high confidence |
| Complete pipeline, one face, flip TTA | {H['gpu_e2e_ms']:.1f} ms on GPU ({H['gpu_fps']:.0f} FPS), {H['cpu_e2e_ms']:.1f} ms on CPU ({H['cpu_fps']:.1f} FPS) |
| Worst image damage | {min(H['robustness_worst'], key=H['robustness_worst'].get)}: {min(H['robustness_worst'].values()):+.1f} pp accuracy |

With this training budget the CNN trained from scratch is the best model. It is ahead of HOG and of both MobileNetV3-Small versions ({mnet_acc*100:.1f}% fine-tuned, {probe_acc*100:.1f}% with a frozen backbone). The fine-tuned MobileNet was still improving after six epochs, so this does not show that pretraining cannot help. 7.67% of the test images have an exact copy in the training pool, and the clean-test score of {H['clean_test_accuracy']*100:.1f}% is the better estimate for new faces. The model is {_cal_quality} on this test set but loses a lot of accuracy when images are noisy, blurred or compressed.

This notebook wrote {len(FIGURES)} figures to `reports/figures/`, the result tables to `reports/results/`, and the models, `results.json` and `test_predictions.csv` to `models/`.

*DeepFER · Mitesh Chavan · December 2026 · {C.GITHUB_URL} · Presentation video: {C.VIDEO_PLACEHOLDER}*
"""
display(Markdown(summary))
print(f"Notebook finished in {RESULTS['meta']['notebook_seconds']/60:.1f} min.")
''')
