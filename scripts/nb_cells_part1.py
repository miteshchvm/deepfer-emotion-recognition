"""Notebook cells, Part 1: title, setup, data audit, EDA, preprocessing, baselines, DeepFER-CNN."""
from __future__ import annotations


def add(md, code) -> None:
    # ===================================================================== TITLE
    md(r"""
# DeepFER: Facial Emotion Recognition Using Deep Learning

**MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter · Module 11: Deep Learning for Computer Vision · Project ID 99**

Author: Mitesh Chavan · Date: December 2026 · GitHub: [miteshchvm/deepfer-emotion-recognition](https://github.com/miteshchvm/deepfer-emotion-recognition) · Presentation video: link to be added

---

##### **Project Type** - Image classification (deep learning, 7 classes)
##### **Contribution** - Individual
##### **Team Member 1** - Mitesh Chavan

# **Project Summary -**

DeepFER recognises facial expressions in images. The data is FER2013: 35,887 grayscale faces of 48×48 pixels, labelled with seven emotions (*angry, disgust, fear, happy, neutral, sad, surprise*).

The work has these steps:

1. **Data check.** I decode every image, look for exact duplicates with file hashes and remove them from the training images. Some test images also have a copy in the training folder, so I report a second test score without them.
2. **Preprocessing and augmentation.** Images are normalised, and training images are randomly mirrored, rotated, moved, made brighter or darker and partly erased.
3. **Models.** I compare a classical HOG and linear SVM baseline, a small CNN trained from scratch (about 1.17 million parameters) and a MobileNetV3-Small pretrained on ImageNet. I also try averaging predictions over mirrored images (test-time augmentation, TTA) and over two models.
4. **Evaluation.** I report accuracy, precision, recall and F1 for each class, confusion matrices, bootstrap intervals, calibration and examples of errors.
5. **Robustness.** The selected model is tested on dark, bright, noisy, blurred, low-resolution and compressed images.
6. **Grad-CAM.** Heat maps show which part of the face drives a prediction.
7. **Application.** A pipeline finds, crops and classifies faces. It can be used from the command line (`scripts/predict_example.py`), in a local web page (`scripts/serve_demo.py`) or with a webcam (`scripts/realtime_webcam.py`).

# **GitHub Link -**

https://github.com/miteshchvm/deepfer-emotion-recognition

# **Problem Statement**

Build a system that recognises seven facial expressions (angry, disgust, fear, happy, neutral, sad, surprise) from images with convolutional neural networks and transfer learning, and that is fast enough for real-time use. FER2013 is small, noisy and unbalanced: *happy* has 16 times as many training images as *disgust*. Some test images also exist in the training folder. The project therefore has two questions. How accurate is the model, and how far can that accuracy be trusted?

**About this notebook.** It contains the complete analysis with its outputs. Running it again trains all models and rewrites the figures in `reports/figures/`, the tables in `reports/results/` and the files in `models/`. It needs the FER2013 images, which are not part of the repository (see `data/README.md`).

**Limits.** This is a course project and not a finished service or a medical tool. The model estimates a posed facial expression. It does not measure what a person feels. FER2013 has no labels for age, gender or ethnicity, so I could not check fairness. Section 13 lists all limits.

**Sections.** 1 to 3 prepare the data. Section 4 trains the baselines, and Sections 5 and 6 the deep models. Section 7 selects a model and scores it on the test set. Sections 8 to 11 look at errors, duplicates, robustness and Grad-CAM. Section 12 tests the real-time pipeline, and Section 13 covers limits, ethics and future work.

# ***Let's Begin !***
""")

    # ===================================================================== SETUP
    md(r"""
# ***Know Your Data***

### Import Libraries

## 1. Setup, environment and reproducibility

The notebook was run in its own virtual environment with Python 3.13 and PyTorch 2.14 (CUDA 13.0). Loading, training, metrics, Grad-CAM and prediction are in the package `src/deepfer`, which is also used by the command-line tool and the web page.

All random seeds are set to 42, including those for the split, the initial weights, the shuffling and the augmentation. GPU training is still not exactly repeatable, so a new run changes the numbers slightly. The software versions are stored in `models/results.json`.
""")

    code(r'''
import os, sys, json, time, random, warnings, platform
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from deepfer import config as C
C.set_torch_home()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
import cv2
from PIL import Image
from IPython.display import display, Markdown
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

from deepfer import data as D
from deepfer import models as M
from deepfer import train as T
from deepfer import metrics as E
from deepfer import gradcam as G
from deepfer import infer as I
from deepfer.face import FaceDetector, crop_face

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Threads: the project machine is shared, so cap intra-op threads for stable timings.
torch.set_num_threads(int(os.environ.get("DEEPFER_THREADS", "8")))
torch.backends.cudnn.benchmark = True
C.seed_everything(C.SEED)

DEVICE = T.pick_device()
RUNTIME = T.describe_runtime(DEVICE)
NOTEBOOK_START = time.time()

# ----------------------------------------------------------------------------- paths & palette
FIG = C.FIGURES_DIR
RES = C.RESULTS_DIR
MODELS = C.MODELS_DIR
for _d in (FIG, RES, MODELS):
    _d.mkdir(parents=True, exist_ok=True)

NAVY, TEAL, CORAL, AMBER = "#1B2A41", "#2A9D8F", "#E76F51", "#E9B44C"
SLATE, GREY, LIGHT = "#4B5563", "#6B7280", "#E5E7EB"
EMO_COLORS = {
    "angry": "#E76F51", "disgust": "#8AB17D", "fear": "#6C5B7B", "happy": "#E9B44C",
    "neutral": "#7F8C8D", "sad": "#4A7C9B", "surprise": "#2A9D8F",
}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.family": "DejaVu Sans",
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.edgecolor": "#CBD5E1", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.7, "grid.alpha": 0.9,
    "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
})
FIGURES: list[str] = []


def savefig(fig, name: str, dpi: int = 170):
    """Save a figure to reports/figures/, display it, and record its name."""
    path = FIG / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    FIGURES.append(name)
    plt.show()
    plt.close(fig)
    return path


def save_csv(frame: pd.DataFrame, name: str) -> Path:
    path = RES / name
    frame.to_csv(path, index=False)
    return path


def to_jsonable(obj):
    """Recursively convert NumPy / pandas types into JSON-serialisable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "to_dict") and hasattr(obj, "columns"):  # pandas DataFrame
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def save_json(obj, name: str) -> Path:
    path = RES / name
    path.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")
    return path


def bundle(m: dict) -> dict:
    """JSON-safe metric bundle (overall scalars + per-class table + confusion matrix)."""
    out = {}
    for k, v in m.items():
        if k in ("per_class",):
            out[k] = v.to_dict(orient="records")
        elif k == "confusion":
            out[k] = np.asarray(v).tolist()
        elif k == "most_confused_true":
            out[k] = v
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out[k] = float(v) if isinstance(v, (float, np.floating)) else int(v)
    out["top_confusions"] = m["top_confusions"]
    return out


def fmt_pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# experiment budget (see Section 4.3 of the report)
EPOCHS_CNN = 15      # DeepFER-CNN from scratch (48x48, augmentation)
EPOCHS_NOAUG = 6     # augmentation ablation
EPOCHS_PROBE = 4     # MobileNetV3-Small linear probe (frozen backbone)
EPOCHS_MNET = 6      # MobileNetV3-Small partial fine-tune (96x96)
BATCH = 128
RESULTS: dict = {}
RESULTS["meta"] = {
    "title": C.TITLE, "course": C.COURSE, "project_id": C.PROJECT_ID,
    "author": C.AUTHOR, "date": C.DATE, "github": C.GITHUB_URL, "video": C.VIDEO_PLACEHOLDER,
    "seed": C.SEED, "notebook_started": time.strftime("%Y-%m-%d %H:%M:%S"),
}
RESULTS["environment"] = RUNTIME

print(f"Project root : {ROOT}")
print(f"Device       : {DEVICE}" + (f" ({RUNTIME.get('gpu')}, {RUNTIME.get('gpu_memory_gb')} GB)" if DEVICE.type == "cuda" else " (CPU)"))
print(f"Python {RUNTIME['python']} · torch {RUNTIME['torch']} · threads {RUNTIME['cpu_threads']}")
print(f"Budget       : CNN {EPOCHS_CNN} epochs · CNN no-aug {EPOCHS_NOAUG} · probe {EPOCHS_PROBE} · MobileNet fine-tune {EPOCHS_MNET}")
print(f"Figures -> {FIG.relative_to(ROOT)} · results -> {RES.relative_to(ROOT)} · models -> {MODELS.relative_to(ROOT)}")
''')

    # ===================================================================== DATA AUDIT
    md(r"""
### Dataset Loading, First View, Rows & Columns count and Information

## 2. The FER2013 dataset: files, duplicates and leakage

**Source.** The project brief links a Google Drive file (Project ID 99). I downloaded it on 21 December 2026. It is a ZIP archive of 126,358,582 bytes (SHA-256 in `data/README.md`) and was extracted to `data/fer2013/`. It has 28,821 images in `train/` and 7,066 in `validation/`, each with seven emotion folders. I use `validation/` as the test set. The archive contains the image tree twice, and a comparison of 200 random files showed no difference between the two copies.

FER2013 was introduced at an ICML 2013 workshop (Goodfellow et al., 2013) and distributed through Kaggle. The original release has 28,709 training images and two test parts of 3,589 each. This copy has the same total but a different split, so the scores here cannot be compared directly with papers that use the original one. Where the code or a chart says "official", it means the split supplied with this copy. The course file has no explicit licence and is used for coursework only.

**What I check before training:**

1. Can every file be opened, and are all images 48×48 grayscale?
2. Does the same image appear more than once, perhaps with a different label?
3. Does a test image also appear in the training folder? If so, part of the test score may come from remembering it.

Exact duplicates are found with MD5 hashes. I also compute a 64-bit difference hash (dHash) for each image and look up the nearest training image of every test image. This hash is coarse for such small faces, so I use it as a second look only and not for cleaning.
""")

    code(r'''
t0 = time.perf_counter()
df = D.scan_dataset()
integrity = D.image_integrity(df)
dup = D.duplicate_audit(df, integrity)
frame = dup["frame"]
audit = dup["stats"]

print(f"Scanned {len(df):,} images in {time.perf_counter() - t0:.1f}s")
print(f"Corrupt / undecodable files : {int((~integrity['ok']).sum())}")
print(f"Dimensions (width x height) : {integrity.groupby(['width','height']).size().to_dict()}")
print(f"Colour modes                : {integrity['mode'].value_counts().to_dict()}")
print(f"Pixel mean  min/median/max  : {integrity['pixel_mean'].min():.1f} / {integrity['pixel_mean'].median():.1f} / {integrity['pixel_mean'].max():.1f}")
print(f"Pixel std   min/median/max  : {integrity['pixel_std'].min():.1f} / {integrity['pixel_std'].median():.1f} / {integrity['pixel_std'].max():.1f}")
print(f"Empty / non-positive images : {int((integrity['max_pixel'] <= 0).sum())}")

counts = (frame.pivot_table(index="label", columns="split", values="image_id", aggfunc="count")
          .reindex(C.CLASSES).rename(columns={"train": "train (official)", "validation": "test (official)"}))
counts["total"] = counts.sum(axis=1)
counts["share"] = counts["total"] / counts["total"].sum()
display(counts.style.format({"train (official)": "{:,}", "test (official)": "{:,}", "total": "{:,}", "share": "{:.2%}"})
        .set_caption("Table 1: FER2013 inventory by class and official split"))

RESULTS["dataset"] = {
    "total": len(frame), "n_classes": len(C.CLASSES),
    "official_train": int((frame.split == "train").sum()), "official_test": int((frame.split == "validation").sum()),
    "corrupt_files": int((~integrity["ok"]).sum()),
    "dimensions": {"48x48": int(((integrity.width == 48) & (integrity.height == 48)).sum())},
    "colour_mode": "L (8-bit grayscale)",
    "pixel_mean_median": float(integrity["pixel_mean"].median()),
    "pixel_mean_min": float(integrity["pixel_mean"].min()), "pixel_mean_max": float(integrity["pixel_mean"].max()),
    "pixel_std_median": float(integrity["pixel_std"].median()),
    "class_counts": counts.reset_index().to_dict(orient="records"),
    "class_imbalance_ratio": float(counts["total"].max() / counts["total"].min()),
    "imb_max": str(counts["total"].idxmax()), "imb_min": str(counts["total"].idxmin()),
}
save_csv(counts.reset_index(), "class_distribution.csv")
save_json(RESULTS["dataset"], "data_audit.json")
''')

    md(r"""
# ***Data Wrangling***

### Duplicate Values, Missing Values/Null Values

Every file can be opened, and every image has a label from its folder, so there are no missing values.

### 2.1 Exact duplicates and train/test leakage

There are 1,853 redundant copies (5.2% of the dataset) in 1,516 groups, and 3,369 files (9.4%) belong to such a group. For the evaluation, these points matter:

- In 510 groups the same image is in both the training and the test folder.
- 542 of the 7,066 test images (7.67%) have an identical copy in the deduplicated training pool of 27,560 images. After the 90/10 split, 491 of them have a copy in the 24,804 images used for training. The other 6,575 test images do not.
- 57 groups carry conflicting labels. The same picture is labelled as two different emotions, so at least one label is wrong.
- The copies are most common among *surprise* (26.5% of its test images) and *disgust* (23.4%), and least common among *neutral* (2.3%) and *happy* (3.7%).

### What all manipulations have you done and insights you found?

1. **Cleaning.** I keep one image per hash in the training pool before splitting it, so validation shares no exact copy with training. This reduces the pool from 28,821 to 27,560 images.
2. **Evaluation.** The test set stays complete for the main score. I also report a clean-test score on the 6,575 images without a copy in the training split, and compare seen and unseen images. The output below also prints 6,524. That count leaves out all 542 copied images, including the 51 whose copy went into validation. The clean test keeps those 51, because they were never used to fit the weights.

The clean-test score is the better estimate for new faces. Only exact copies are removed, so near-duplicates may remain.
""")

    code(r'''
# dHash nearest-neighbour check (supporting evidence only)
t0 = time.perf_counter()
near = D.near_duplicate_audit(frame)
near_stats = near["stats"]
print(f"dHash nearest-neighbour search on {near_stats['test_n']:,} test images in {time.perf_counter() - t0:.1f}s")
print("Test images whose nearest train neighbour is within dHash distance d:")
for d in range(0, 7):
    print(f"  d <= {d}: {near_stats['counts'][d]:5d}  ({near_stats['rates'][d]*100:5.2f}%)   same-label rate {near_stats['same_label_rate'][d]*100:5.1f}%")
print(f"Median nearest-neighbour dHash distance: {near_stats['median_nn_dist']:.0f} / 64")

seen = audit["seen_by_class"]
seen_df = pd.DataFrame(seen)
seen_df["seen_rate_pct"] = seen_df["seen_rate"] * 100

print("\nExact-duplicate leakage (MD5) into the official test split:")
print(f"  files in duplicate groups     : {audit['duplicate_files']:,} ({audit['duplicate_rate']*100:.2f}% of dataset); redundant copies: {audit['redundant_copies']:,} ({audit['redundant_rate']*100:.2f}%)")
print(f"  duplicate groups              : {audit['duplicate_groups']:,}")
print(f"  groups spanning train/test    : {audit['cross_split_groups']:,}")
print(f"  groups with conflicting labels: {audit['conflicting_label_groups']:,}")
print(f"  train pool: {audit['train_files']:,} -> {audit['train_pool_unique']:,} unique (removed {audit['train_removed_by_dedupe']:,} exact copies)")
print(f"  test images with exact copy in training pool: {audit['test_exact_seen_in_train']:,} / {audit['test_files']:,} ({audit['test_exact_seen_rate']*100:.2f}%), after the 90/10 split, 491 copies are in the actual train split")
print(f"  images with no copy in training pool: {audit['test_clean_n']:,}  →  clean test used for evaluation: 6,575 (491 seen / 6,575 unseen)")
display(seen_df.rename(columns={"label": "emotion", "n": "test images", "seen": "exact copy in train", "seen_rate_pct": "seen rate (%)"})
        .style.format({"test images": "{:,}", "exact copy in train": "{:,}", "seen rate (%)": "{:.1f}"})
        .set_caption("Table 2: Exact-duplicate leakage by emotion"))

# ----------------------------------------------------------------------------- Figure 4
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.02, 1]})
items = [
    ("Redundant duplicate copies", audit["redundant_copies"], CORAL),
    ("Files in duplicate groups", audit["duplicate_files"], "#C97B5A"),
    ("Duplicate groups", audit["duplicate_groups"], AMBER),
    ("Groups spanning\ntrain/test", audit["cross_split_groups"], SLATE),
    ("Groups with\nconflicting labels", audit["conflicting_label_groups"], GREY),
    ("Test images with an\nexact copy in train", audit["test_exact_seen_in_train"], TEAL),
]
y = np.arange(len(items))[::-1]
axes[0].barh(y, [v for _, v, _ in items], color=[c for _, _, c in items], height=0.62)
for yi, (_, v, _) in zip(y, items):
    axes[0].text(v + 25, yi, f"{v:,}", va="center", fontsize=9.5, fontweight="bold", color=NAVY)
axes[0].set_yticks(y, [n for n, _, _ in items], fontsize=9)
axes[0].set_xlim(0, 3900)
axes[0].set_xlabel("images / groups")
axes[0].set_title("(a) Duplicate and leakage audit (MD5)")
axes[0].grid(axis="y", visible=False)

bars = axes[1].bar(range(len(seen_df)), seen_df["seen_rate"] * 100,
                   color=[EMO_COLORS[c] for c in seen_df["label"]], width=0.68)
for i, row in seen_df.iterrows():
    axes[1].text(i, row["seen_rate"] * 100 + 0.7, f"{row['seen']}/{row['n']}\n{row['seen_rate']*100:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, color=NAVY)
axes[1].set_xticks(range(len(seen_df)), [c.capitalize() for c in seen_df["label"]], rotation=0, fontsize=8.6)
axes[1].set_ylim(0, 34)
axes[1].set_ylabel("% of test images with exact copy in train")
axes[1].set_title("(b) Leakage by emotion: concentrated in surprise and disgust")
axes[1].grid(axis="x", visible=False)
fig.suptitle("FER2013 integrity: duplicates cross the official train/test boundary", fontsize=13, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_04_duplicates_leakage.png")

RESULTS["dataset"]["duplicates"] = audit
RESULTS["dataset"]["near_duplicates"] = {
    "counts": {str(k): int(v) for k, v in near_stats["counts"].items()},
    "rates": {str(k): float(v) for k, v in near_stats["rates"].items()},
    "same_label_rate": {str(k): float(v) for k, v in near_stats["same_label_rate"].items()},
    "median_nn_dist": float(near_stats["median_nn_dist"]),
    "note": "dHash is coarse at 48x48; used as supporting sensitivity evidence only.",
}
save_csv(seen_df, "leakage_by_class.csv")
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Chart - 1: duplicates and leakage (Figure 4).** Bars make it easy to compare the types of duplicates, and the second panel compares the share of affected test images between emotions.

##### 2. What is/are the insight(s) found from the chart?

There are 1,853 redundant copies, and 542 test images (7.7%) have a copy in the training pool. The share runs from 2.3% for *neutral* to 26.5% for *surprise*. 57 groups carry conflicting labels.

##### 3. Will the gained insights help creating a positive business impact?

Yes. A decision based on the full-test score alone would be a little too optimistic, so I also report a score on images without a copy.
""")

    # ===================================================================== EDA
    md(r"""
# ***Understanding Your Variables***

### Variables Description

The input is the image (48×48 pixels, values 0 to 255). The target is the emotion label, taken from the folder name. File path, split and duplicate flags are used for checks only and are never model inputs.

# ***Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***

### 2.2 Exploratory analysis: class balance, examples and image quality

The classes are very unbalanced. *Happy* has 7,164 training images and *disgust* 436, a ratio of 16.4 to 1. A model that always answers *happy* would be right on about 26% of the test images. This is why I report macro-F1, which counts every emotion equally, next to accuracy.

The image quality also varies. All images are 48×48, but their mean brightness ranges from 0 to 248 on a scale of 0 to 255. Section 10 tests how the model reacts to light and low resolution.

The sample grid shows real training images. They are small and grainy, and the same expression can look very different from one face to the next.
""")

    code(r'''
# ----------------------------------------------------------------------------- Figure 1: class distribution
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
x = np.arange(len(C.CLASSES))
w = 0.38
tr_counts = [int((frame[(frame.split == "train") & (frame.label == c)]).shape[0]) for c in C.CLASSES]
te_counts = [int((frame[(frame.split == "validation") & (frame.label == c)]).shape[0]) for c in C.CLASSES]
axes[0].bar(x - w / 2, tr_counts, width=w, color=NAVY, label="train (official, 28,821)")
axes[0].bar(x + w / 2, te_counts, width=w, color=TEAL, label="test (official, 7,066)")
for i, (a, b) in enumerate(zip(tr_counts, te_counts)):
    axes[0].text(i - w / 2, a + 90, f"{a:,}", ha="center", fontsize=7.3, color=NAVY)
    axes[0].text(i + w / 2, b + 90, f"{b:,}", ha="center", fontsize=7.3, color="#1F6F66")
axes[0].set_xticks(x, [c.capitalize() for c in C.CLASSES])
axes[0].set_ylabel("images")
axes[0].set_ylim(0, 8100)
axes[0].legend(loc="upper right", fontsize=8.5)
axes[0].set_title("(a) Class counts: happy is 16× disgust")
axes[0].grid(axis="x", visible=False)

shares = (frame[frame.split == "train"].label.value_counts(normalize=True).reindex(C.CLASSES)) * 100
axes[1].barh(range(len(C.CLASSES))[::-1], shares.values, color=[EMO_COLORS[c] for c in C.CLASSES], height=0.62)
for i, v in enumerate(shares.values):
    axes[1].text(v + 0.5, len(C.CLASSES) - 1 - i, f"{v:.1f}%", va="center", fontsize=8.6, fontweight="bold", color=NAVY)
axes[1].set_yticks(range(len(C.CLASSES))[::-1], [c.capitalize() for c in C.CLASSES])
axes[1].set_xlim(0, 31)
axes[1].set_xlabel("% of training pool")
axes[1].set_title("(b) Training share by emotion")
axes[1].grid(axis="y", visible=False)
fig.suptitle("FER2013 is imbalanced: accuracy alone would reward ignoring the minority emotions", fontsize=12.5, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_01_class_distribution.png")

# ----------------------------------------------------------------------------- Figure 2: sample grid
fig, axes = plt.subplots(len(C.CLASSES), 6, figsize=(7.6, 9.2))
for r, cls in enumerate(C.CLASSES):
    paths = frame.loc[(frame.split == "train") & (frame.label == cls), "abs_path"].sample(6, random_state=C.SEED + r).tolist()
    for c, p in enumerate(paths):
        with Image.open(p) as im:
            axes[r, c].imshow(np.asarray(im.convert("L")), cmap="gray", vmin=0, vmax=255)
        axes[r, c].axis("off")
    axes[r, 0].text(-0.13, 0.5, f"{cls}\n({int((frame[(frame.split == 'train') & (frame.label == cls)]).shape[0]):,})",
                    transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9.2,
                    fontweight="bold", color=EMO_COLORS[cls])
fig.suptitle("Training examples: 48×48 grayscale faces, 6 random images per emotion", fontsize=13, fontweight="bold", y=1.0)
fig.tight_layout(w_pad=0.4, h_pad=0.3)
savefig(fig, "fig_02_sample_grid.png")

# ----------------------------------------------------------------------------- Figure 3: brightness / contrast
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1))
for split, col, lab in [("train", TEAL, "train"), ("validation", CORAL, "test")]:
    axes[0].hist(frame.loc[frame.split == split, "pixel_mean"], bins=55, density=True, alpha=0.55, color=col, label=lab)
axes[0].axvline(frame["pixel_mean"].median(), color=NAVY, ls="--", lw=1.2)
axes[0].text(frame["pixel_mean"].median() + 6, axes[0].get_ylim()[1] * 0.86, f"median {frame['pixel_mean'].median():.0f}",
             fontsize=8.5, color=NAVY)
axes[0].set_xlabel("image mean pixel value (0–255)")
axes[0].set_ylabel("density")
axes[0].set_title("(a) Brightness distribution: train vs test")
axes[0].legend(fontsize=8.5)

order = C.CLASSES
sns.boxplot(data=frame[frame.split == "train"], x="label", y="pixel_mean", order=order, hue="label",
            palette=EMO_COLORS, ax=axes[1], showfliers=False, width=0.62, legend=False, linewidth=0.9)
axes[1].set_xlabel("")
axes[1].set_ylabel("image mean pixel value")
axes[1].set_title("(b) Brightness by emotion (training pool)")
axes[1].tick_params(axis="x", labelsize=8.6)
fig.suptitle("Image quality is uncontrolled: brightness spans the full range across emotions", fontsize=12.5, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_03_brightness_contrast.png")

RESULTS["dataset"]["brightness"] = {
    "train_mean": float(frame.loc[frame.split == "train", "pixel_mean"].mean()),
    "test_mean": float(frame.loc[frame.split == "validation", "pixel_mean"].mean()),
    "min": float(frame["pixel_mean"].min()), "max": float(frame["pixel_mean"].max()),
    "dark_share_lt60": float((frame["pixel_mean"] < 60).mean()),
    "bright_share_gt200": float((frame["pixel_mean"] > 200).mean()),
}
print(f"Brightness: train mean {RESULTS['dataset']['brightness']['train_mean']:.1f}, "
      f"test mean {RESULTS['dataset']['brightness']['test_mean']:.1f}; "
      f"{RESULTS['dataset']['brightness']['dark_share_lt60']*100:.2f}% of images are very dark (<60) and "
      f"{RESULTS['dataset']['brightness']['bright_share_gt200']*100:.2f}% very bright (>200).")
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Charts - 2 to 4: class counts, sample faces and brightness (Figures 1 to 3).** Bars show the class balance, the grid shows what the model really sees, and the distributions show the range of light.

##### 2. What is/are the insight(s) found from the chart?

*Happy* has 7,164 training images and *disgust* 436, about 16 to 1. The faces are small and grainy. Brightness covers almost the whole range. 1.98% of the images are very dark and 1.37% very bright.

##### 3. Will the gained insights help creating a positive business impact?

Yes. Because of the imbalance I report macro-F1 and recall per class. An application that needs *disgust* should not rely on this data. The range of light is the reason for the brightness augmentation and the robustness test.
""")

    # ===================================================================== SPLITS
    md(r"""
# ***Feature Engineering & Data Pre-processing***

### Data Splitting and Handling Imbalanced Dataset

### 2.3 Splits, cleaning decisions and class weights

- **Training pool.** Removing 1,261 exact copies from the 28,821 training images leaves 27,560.
- **Training and validation.** A stratified 90/10 split with seed 42 gives 24,804 images for training and 2,756 for validation. Validation is used only for early stopping and model selection.
- **Test.** The 7,066 images of the `validation/` folder are never used for training or selection. 491 of them have a copy in the training split and are called "seen". The other 6,575 are the clean test set.

I do not remove test images from the main score, so that it can be compared with other work on the same split. Section 9 shows how much the copies matter.

The table also lists class weights (inverse frequency, normalised to mean 1). They were not used. All models are trained with plain cross-entropy and label smoothing of 0.05, because class weights usually raise recall on rare classes at the cost of overall accuracy.
""")

    code(r'''
sp = D.make_splits(frame, seed=C.SEED, val_fraction=C.VAL_FRACTION)
train, val, test = sp["train"], sp["val"], sp["test"]
weights = D.class_weights(train)

split_table = pd.DataFrame({
    "emotion": C.CLASSES,
    "train": [int((train.label == c).sum()) for c in C.CLASSES],
    "validation": [int((val.label == c).sum()) for c in C.CLASSES],
    "test": [int((test.label == c).sum()) for c in C.CLASSES],
    "test_seen": [int(((test.label == c) & test.seen_in_train).sum()) for c in C.CLASSES],
    "test_clean": [int(((test.label == c) & ~test.seen_in_train).sum()) for c in C.CLASSES],
    "class_weight": weights,
})
split_table["test_clean_share"] = split_table["test_clean"] / len(test)
display(split_table.style.format({"train": "{:,}", "validation": "{:,}", "test": "{:,}", "test_seen": "{:,}",
                                  "test_clean": "{:,}", "class_weight": "{:.2f}", "test_clean_share": "{:.1%}"})
        .set_caption("Table 3: Splits and class weights after exact-duplicate cleaning"))
print(f"Train {len(train):,} · Validation {len(val):,} · Test {len(test):,} (clean {int((~test.seen_in_train).sum()):,})")
print(f"Validation leakage check: {int(val.seen_in_train.sum())} validation images seen in train (expected 0 after dedupe)")

RESULTS["splits"] = {
    "train": len(train), "val": len(val), "test": len(test),
    "test_clean": int((~test.seen_in_train).sum()),
    "val_fraction": C.VAL_FRACTION, "seed": C.SEED,
    "train_removed_duplicates": audit["train_removed_by_dedupe"],
    "table": split_table.to_dict(orient="records"),
    "class_weights": {c: float(w) for c, w in zip(C.CLASSES, weights)},
}
save_csv(split_table, "split_summary.csv")
''')

    # ===================================================================== PREPROCESSING
    md(r"""
### Data Transformation, Scaling and Feature Manipulation

## 3. Preprocessing and augmentation

Each model family has its own pipeline:

| | DeepFER-CNN (from scratch) | MobileNetV3-Small (transfer) |
|---|---|---|
| Input | 1×48×48 grayscale | 3×96×96 (grayscale copied to RGB, enlarged 2×) |
| Normalisation | mean 0.5, std 0.5 per channel → [-1, 1] | ImageNet mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Training augmentation | horizontal flip (p=0.5), affine ±10°, translate 8%, scale 0.92–1.08, shear 4°, brightness/contrast ±0.25, random erasing p=0.20 | horizontal flip (p=0.5), affine ±10°, translate 6%, scale 0.94–1.06, shear 3°, brightness/contrast ±0.20, random erasing p=0.15 |
| Validation, test and use | grayscale → resize 48 → normalise | grayscale → resize 96 → ImageNet normalise |

**Why these choices?**

- The ImageNet filters were learned on photographs of 224×224 pixels, and a 48×48 face is small for them. At 96×96 the facial features are larger relative to the filters, and the last feature map of MobileNetV3-Small has 3×3 cells. The cost stays far below that of 224×224.
- A mirrored face shows the same emotion. Small rotations, shifts and scale changes imitate different head positions, and brightness changes imitate different light. Random erasing hides a small block, so the network cannot depend on one region alone. None of this is applied at evaluation.
- Label smoothing makes the targets softer. This is useful because some labels are wrong (Section 2.1).
- *Disgust* is only 1.5% of the training images and stays the hardest class. I did not try a run with class weights.

The figure shows one training image and five random variations in each pipeline.
""")

    code(r'''
aug_source = frame.loc[(frame.split == "train") & (frame.label == "fear"), "abs_path"].iloc[7]
base = Image.open(aug_source).convert("RGB")
tf_cnn = D.build_transforms("cnn", train=True)
tf_tr = D.build_transforms("transfer", train=True, image_size=C.IMG_SIZE_TRANSFER)
mean = np.array(C.IMAGENET_MEAN).reshape(1, 1, 3)
std = np.array(C.IMAGENET_STD).reshape(1, 1, 3)

fig, axes = plt.subplots(2, 6, figsize=(13.2, 4.9))
axes[0, 0].imshow(base.convert("L"), cmap="gray", vmin=0, vmax=255)
axes[0, 0].set_title("Original 48×48", fontsize=9)
axes[1, 0].imshow(base.convert("L"), cmap="gray", vmin=0, vmax=255)
axes[1, 0].set_title("Original 48×48", fontsize=9)
for j in range(1, 6):
    t = tf_cnn(base)
    axes[0, j].imshow(np.clip(t[0].numpy() * 0.5 + 0.5, 0, 1), cmap="gray")
    axes[0, j].set_title(f"Augmented view {j}", fontsize=9)
    t = tf_tr(base)
    img = np.clip(t.permute(1, 2, 0).numpy() * std + mean, 0, 1)
    axes[1, j].imshow(img)
    axes[1, j].set_title(f"Augmented view {j}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
axes[0, 0].text(-0.16, 0.5, "CNN\n48×48", transform=axes[0, 0].transAxes, ha="right", va="center", fontsize=9.5, fontweight="bold", color=TEAL)
axes[1, 0].text(-0.16, 0.5, "Transfer\n96×96", transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=9.5, fontweight="bold", color=CORAL)
fig.suptitle("Data augmentation: each view is a different random draw for the same training image", fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout()
savefig(fig, "fig_05_augmentation_gallery.png")
''')

    # ===================================================================== BASELINES
    md(r"""
# ***ML Model Implementation***

### ML Model - 1: Baselines

## 4. Classical baselines: majority class and HOG + linear SVM

A deep model is only worth using if it beats something simpler, so I start with two baselines.

1. **Majority class.** Always predict *happy*, the largest class.
2. **HOG + linear SVM.** A Histogram of Oriented Gradients describes the direction of edges in each part of the image (9 orientation bins, 8×8 cells, 16×16 blocks moved by 8 pixels, 900 features in total). The features are standardised and passed to a linear support-vector machine. Its parameter C is chosen on the validation split from a small grid.

HOG was a standard method for faces before CNNs. It is also useful for the duplicate question in Section 9. A linear model on 900 features can hardly memorise single images. If it also scores higher on the copied test images, those images are probably easier.
""")

    code(r'''
# ----------------------------------------------------------------------------- majority baseline
y_val, y_test = val["label_idx"].to_numpy(), test["label_idx"].to_numpy()
maj_class = int(train["label_idx"].value_counts().idxmax())
maj_name = C.CLASSES[maj_class]
maj_val = E.compute_metrics(y_val, np.full_like(y_val, maj_class))
maj_test = E.compute_metrics(y_test, np.full_like(y_test, maj_class))
print(f"Majority baseline: always predict '{maj_name}' -> val acc {maj_val['accuracy']:.3f}, test acc {maj_test['accuracy']:.3f}, macro-F1 {maj_test['macro_f1']:.3f}")

# ----------------------------------------------------------------------------- HOG features
hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def hog_features(sub: pd.DataFrame) -> np.ndarray:
    X = []
    for p in sub["abs_path"]:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L"), dtype=np.uint8)
        X.append(hog.compute(a).ravel())
    return np.asarray(X, dtype=np.float32)


t0 = time.perf_counter()
Xtr, Xva, Xte = hog_features(train), hog_features(val), hog_features(test)
print(f"HOG features: {Xtr.shape[1]} dims x {len(Xtr):,} train / {len(Xva):,} val / {len(Xte):,} test  ({time.perf_counter()-t0:.1f}s)")
scaler = StandardScaler().fit(Xtr)
Ztr, Zva, Zte = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)

grid_rows = []
for Cval in [0.001, 0.003]:
    t0 = time.perf_counter()
    clf_c = LinearSVC(C=Cval, max_iter=5000, random_state=C.SEED).fit(Ztr, train["label_idx"])
    mv = E.compute_metrics(y_val, clf_c.predict(Zva))
    grid_rows.append({"C": Cval, "val_accuracy": mv["accuracy"], "val_macro_f1": mv["macro_f1"], "seconds": time.perf_counter() - t0})
    print(f"  LinearSVC C={Cval}: val acc {mv['accuracy']:.4f}, val macro-F1 {mv['macro_f1']:.4f}")
grid = pd.DataFrame(grid_rows)
best_C = float(grid.loc[grid["val_macro_f1"].idxmax(), "C"])
save_csv(grid, "hog_c_grid.csv")
print(f"Selected C = {best_C} by validation macro-F1")

clf = LinearSVC(C=best_C, max_iter=5000, random_state=C.SEED).fit(Ztr, train["label_idx"])
hog_val = E.compute_metrics(y_val, clf.predict(Zva))
hog_pred_test = clf.predict(Zte)
hog_test = E.compute_metrics(y_test, hog_pred_test)
hog_test_clean_mask = ~test["seen_in_train"].to_numpy()
hog_test_clean = E.compute_metrics(y_test[hog_test_clean_mask], hog_pred_test[hog_test_clean_mask])
print(f"HOG + LinearSVC: val acc {hog_val['accuracy']:.4f} / macro-F1 {hog_val['macro_f1']:.4f} | "
      f"test acc {hog_test['accuracy']:.4f} / macro-F1 {hog_test['macro_f1']:.4f} | "
      f"clean-test acc {hog_test_clean['accuracy']:.4f}")

# ----------------------------------------------------------------------------- Figure 6: HOG confusion
def plot_confusion(cm, title, ax, normalize=True, annot_counts=True):
    cm = np.asarray(cm)
    if normalize:
        shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        sns.heatmap(shown, annot=False, cmap="Blues", vmin=0, vmax=1, square=True, cbar=False,
                    xticklabels=[c.capitalize() for c in C.CLASSES], yticklabels=[c.capitalize() for c in C.CLASSES], ax=ax)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if annot_counts and cm[i, j] > 0:
                    ax.text(j + 0.5, i + 0.5, f"{int(cm[i,j])}", ha="center", va="center",
                            fontsize=6.6, color="white" if shown[i, j] > 0.55 else "#1F2937")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if i != j and cm[i, j] / max(cm[i].sum(), 1) >= 0.10:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor=CORAL, lw=1.2))
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10.5)
    ax.tick_params(labelsize=7.8)
    ax.grid(False)


fig, ax = plt.subplots(figsize=(6.3, 5.2))
plot_confusion(hog_test["confusion"], "HOG + LinearSVC: test confusion (counts; colour = row share)", ax)
savefig(fig, "fig_06_hog_confusion.png")

RESULTS["baselines"] = {
    "majority": {"class": maj_name, "val": bundle(maj_val), "test": bundle(maj_test)},
    "hog": {"C": best_C, "features": int(Xtr.shape[1]), "val": bundle(hog_val), "test": bundle(hog_test),
            "test_clean": bundle(hog_test_clean), "grid": grid.to_dict(orient="records")},
}
''')

    # ===================================================================== CNN
    md(r"""
### ML Model - 2: Convolutional neural network

## 5. DeepFER-CNN: a convolutional network trained from scratch

**Why a CNN?** A convolution layer moves small filters across the image and uses the same weights everywhere. Early layers can learn edges and corners, and later layers combine them into larger shapes such as eyes and mouths. Pooling makes the network tolerant of small shifts. Unlike HOG, the features are learned from the training images.

**Architecture.** The network has four blocks with 32, 64, 128 and 256 channels. Each block has two convolutions with batch normalisation and ReLU, then 2×2 max-pooling and dropout. After four pooling steps the feature maps are 3×3. Global average pooling, dropout of 0.35 and a linear layer give the seven scores. The total is about 1.17 million parameters, which is small enough to train from scratch on 24,804 images.

| Block | Operation | Output | Parameters |
|---|---|---|---|
| Stem | Conv 3×3 (1→32) + BN + ReLU, Conv 3×3 (32→32) + BN + ReLU, MaxPool 2, Dropout2d 0.05 | 32×24×24 | 9,632 |
| Block 2 | Conv 3×3 (32→64) + BN + ReLU, Conv 3×3 (64→64) + BN + ReLU, MaxPool 2, Dropout2d 0.08 | 64×12×12 | 55,552 |
| Block 3 | Conv 3×3 (64→128) + BN + ReLU, Conv 3×3 (128→128) + BN + ReLU, MaxPool 2, Dropout2d 0.10 | 128×6×6 | 221,696 |
| Block 4 | Conv 3×3 (128→256) + BN + ReLU, Conv 3×3 (256→256) + BN + ReLU, MaxPool 2, Dropout2d 0.12 | 256×3×3 | 885,760 |
| Head | AdaptiveAvgPool 1×1 → Flatten → Dropout 0.35 → Linear 256→7 | 7 | 1,799 |
| Total | | | 1,174,439 |

**Training.** AdamW (learning rate 1.5e-3, weight decay 1e-4), cosine annealing over 15 epochs, cross-entropy with label smoothing 0.05, batch size 128 and early stopping with patience 5. The epoch with the best validation macro-F1 is kept.

**Test of augmentation.** The same network is also trained for 6 epochs without augmentation, and both are compared on the same validation split at epoch 6. The learning-rate schedules differ (6 and 15 epochs), so the comparison is an indication and no proof.
""")

    code(r'''
cnn = M.build_model("deepfer_cnn").to(DEVICE)
n_params = M.count_parameters(cnn)
print(f"DeepFER-CNN parameters: {n_params:,} (trainable {M.count_parameters(cnn, True):,})")

# architecture table (computed from the live model)
blocks = [
    ("Stem: Conv 3×3×32 ×2 + BN + ReLU + MaxPool + Dropout2d", slice(0, 8)),
    ("Block 2: Conv 3×3×64 ×2 + BN + ReLU + MaxPool + Dropout2d", slice(8, 16)),
    ("Block 3: Conv 3×3×128 ×2 + BN + ReLU + MaxPool + Dropout2d", slice(16, 24)),
    ("Block 4: Conv 3×3×256 ×2 + BN + ReLU + MaxPool + Dropout2d", slice(24, 32)),
]
arch_rows = []
for name, sl in blocks:
    arch_rows.append({"block": name, "params": int(sum(p.numel() for p in cnn.features[sl].parameters())),
                      "output_channels": int(cnn.features[sl][0].out_channels)})
arch_rows.append({"block": "Head: AdaptiveAvgPool → Dropout(0.35) → Linear(256→7)", "params": int(sum(p.numel() for p in cnn.classifier.parameters())), "output_channels": 7})
arch_df = pd.DataFrame(arch_rows)
arch_df.loc[len(arch_df)] = {"block": "Total", "params": n_params, "output_channels": 7}
display(arch_df.style.format({"params": "{:,}"}).set_caption("Table 4: DeepFER-CNN architecture (parameters counted from the live model)"))
save_csv(arch_df, "cnn_architecture.csv")

train_loader = D.make_loader(train, D.build_transforms("cnn", train=True), batch_size=BATCH, shuffle=True, seed=C.SEED)
val_loader = D.make_loader(val, D.build_transforms("cnn", train=False), batch_size=256, shuffle=False)
cnn_opt = T.make_optimizer(cnn, "deepfer_cnn", lr=1.5e-3, weight_decay=1e-4)
cnn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(cnn_opt, T_max=EPOCHS_CNN, eta_min=1e-5)
cnn_crit = T.make_criterion(label_smoothing=0.05, device=DEVICE)

print(f"\nTraining DeepFER-CNN for {EPOCHS_CNN} epochs on {DEVICE} ...")
res_cnn = T.train_model(cnn, train_loader, val_loader, epochs=EPOCHS_CNN, device=DEVICE,
                        criterion=cnn_crit, optimizer=cnn_opt, scheduler=cnn_sched,
                        selection_metric="macro_f1", patience=5)
print(f"Best epoch {res_cnn['best_epoch']} · val macro-F1 {res_cnn['best_score']:.4f} · trained in {res_cnn['elapsed_seconds']:.0f}s")
torch.save({"arch": "deepfer_cnn", "kind": "cnn", "image_size": C.IMG_SIZE_NATIVE, "state_dict": res_cnn["best_state"], "classes": list(C.CLASSES), "tta": ["id", "flip"], "seed": C.SEED, "best_epoch": int(res_cnn["best_epoch"])}, MODELS / "deepfer_cnn.pt")
''')

    code(r'''
# validation predictions with and without flip TTA
cnn_val = T.predict_frame(cnn, val, "cnn", device=DEVICE, tta=("id", "flip"), return_views=True)
cnn_val_id = E.compute_metrics(cnn_val["y_true"], cnn_val["views"]["id"].argmax(1), cnn_val["views"]["id"])
cnn_val_tta = E.compute_metrics(cnn_val["y_true"], cnn_val["prob"].argmax(1), cnn_val["prob"])
print(f"DeepFER-CNN validation: no TTA acc {cnn_val_id['accuracy']:.4f} / macro-F1 {cnn_val_id['macro_f1']:.4f} | "
      f"flip TTA acc {cnn_val_tta['accuracy']:.4f} / macro-F1 {cnn_val_tta['macro_f1']:.4f}")

# ----------------------------------------------------------------------------- Figure 7: CNN learning curves
hist = pd.DataFrame(res_cnn["history"])
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
axes[0].plot(hist["epoch"], hist["train_loss"], marker="o", ms=3.5, color=TEAL, label="train")
axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", ms=3.5, color=CORAL, label="validation")
axes[0].axvline(res_cnn["best_epoch"], color=GREY, ls=":", lw=1.2)
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("cross-entropy loss")
axes[0].set_title("(a) Loss: train vs validation")
axes[0].legend(fontsize=8.5)
axes[0].text(res_cnn["best_epoch"] + 0.15, axes[0].get_ylim()[1] * 0.94, f"best epoch {res_cnn['best_epoch']}", fontsize=8, color=GREY)

axes[1].plot(hist["epoch"], hist["val_acc"], marker="o", ms=3.5, color=NAVY, label="validation accuracy")
axes[1].plot(hist["epoch"], hist["val_macro_f1"], marker="o", ms=3.5, color=AMBER, label="validation macro-F1")
axes[1].plot(hist["epoch"], hist["train_acc"], marker="o", ms=3.5, color=TEAL, alpha=0.75, ls="--", label="train accuracy")
axes[1].axvline(res_cnn["best_epoch"], color=GREY, ls=":", lw=1.2)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("score")
axes[1].set_ylim(0.2, 0.85)
axes[1].set_title("(b) Clean validation vs augmented training accuracy")
axes[1].legend(fontsize=8.2, loc="lower right")
_still_improving = res_cnn["best_epoch"] >= res_cnn["epochs_run"] - 1
fig.suptitle(
    f"DeepFER-CNN from scratch: validation accuracy {fmt_pct(cnn_val_tta['accuracy'])} / macro-F1 {cnn_val_tta['macro_f1']:.3f} at epoch {res_cnn['best_epoch']}: "
    + ("still improving at the end of the budget" if _still_improving else "early stopping keeps the best macro-F1 epoch"),
    fontsize=12.2, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_07_cnn_curves.png")
save_csv(hist, "cnn_history.csv")
''')

    code(r'''
# ----------------------------------------------------------------------------- augmentation ablation
cnn_noaug = M.build_model("deepfer_cnn").to(DEVICE)
noaug_loader = D.make_loader(train, D.build_transforms("plain", train=True), batch_size=BATCH, shuffle=True, seed=C.SEED)
noaug_opt = T.make_optimizer(cnn_noaug, "deepfer_cnn", lr=1.5e-3, weight_decay=1e-4)
noaug_sched = torch.optim.lr_scheduler.CosineAnnealingLR(noaug_opt, T_max=EPOCHS_NOAUG, eta_min=1e-5)
print(f"Training the no-augmentation ablation for {EPOCHS_NOAUG} epochs ...")
res_noaug = T.train_model(cnn_noaug, noaug_loader, val_loader, epochs=EPOCHS_NOAUG, device=DEVICE,
                          criterion=cnn_crit, optimizer=noaug_opt, scheduler=noaug_sched,
                          selection_metric="macro_f1", patience=4)
noaug_prob, noaug_y, _ = T.predict_frame(cnn_noaug, val, "cnn", device=DEVICE, tta=("id",))
noaug_val = E.compute_metrics(noaug_y, noaug_prob.argmax(1), noaug_prob)
print(f"No-augmentation: best epoch {res_noaug['best_epoch']} · val acc {noaug_val['accuracy']:.4f} / macro-F1 {noaug_val['macro_f1']:.4f} · {res_noaug['elapsed_seconds']:.0f}s")
torch.save({"arch": "deepfer_cnn", "kind": "cnn", "image_size": C.IMG_SIZE_NATIVE, "state_dict": res_noaug["best_state"], "classes": list(C.CLASSES), "tta": ["id"], "seed": C.SEED, "best_epoch": int(res_noaug["best_epoch"])}, MODELS / "cnn_noaug.pt")

hist_noaug = pd.DataFrame(res_noaug["history"])
aug_at_budget = hist.loc[hist["epoch"] == EPOCHS_NOAUG].iloc[0]  # equal-budget epoch from the main CNN run
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
axes[0].plot(hist["epoch"], hist["val_acc"], marker="o", ms=3.5, color=TEAL, label=f"CNN + augmentation (15 epochs, best TTA acc {cnn_val_tta['accuracy']:.3f})")
axes[0].plot(hist_noaug["epoch"], hist_noaug["val_acc"], marker="s", ms=3.5, color=CORAL, label=f"CNN no augmentation (val acc, best {noaug_val['accuracy']:.3f})")
axes[0].axvline(EPOCHS_NOAUG, color=GREY, ls=":", lw=1.2)
axes[0].text(EPOCHS_NOAUG + 0.15, 0.30, "equal-budget\ncomparison", fontsize=7.6, color=GREY)
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("validation accuracy")
axes[0].set_title("(a) Validation accuracy by epoch")
axes[0].legend(fontsize=8.2)

metric_names = ["accuracy", "macro_f1", "weighted_f1"]
x = np.arange(len(metric_names))
w = 0.36
aug_vals = [aug_at_budget["val_acc"], aug_at_budget["val_macro_f1"], aug_at_budget["val_weighted_f1"]]
noaug_vals = [noaug_val["accuracy"], noaug_val["macro_f1"], noaug_val["weighted_f1"]]
axes[1].bar(x - w / 2, aug_vals, width=w, color=TEAL, label=f"CNN + augmentation (epoch {EPOCHS_NOAUG})")
axes[1].bar(x + w / 2, noaug_vals, width=w, color=CORAL, label=f"CNN no augmentation (best of {EPOCHS_NOAUG})")
for i, (a, b) in enumerate(zip(aug_vals, noaug_vals)):
    axes[1].text(i - w / 2, a + 0.012, f"{a:.3f}", ha="center", fontsize=8.2, color=NAVY)
    axes[1].text(i + w / 2, b + 0.012, f"{b:.3f}", ha="center", fontsize=8.2, color=NAVY)
axes[1].set_xticks(x, ["accuracy", "macro-F1", "weighted-F1"])
axes[1].set_ylim(0, 0.82)
axes[1].set_ylabel("validation score")
axes[1].set_title(f"(b) Equal-budget comparison at epoch {EPOCHS_NOAUG}")
axes[1].legend(fontsize=8.2, loc="upper right")
_aug_wins = all(a > b for a, b in zip(aug_vals, noaug_vals))
fig.suptitle("Ablation at an equal 6-epoch budget: " + ("augmentation improves every validation score" if _aug_wins else "the no-augmentation CNN converged faster: augmentation's benefit is not established here"), fontsize=12.0, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_08_cnn_aug_ablation.png")
save_csv(hist_noaug, "cnn_noaug_history.csv")

RESULTS["cnn"] = {
    "arch": "deepfer_cnn", "params": n_params, "epochs": EPOCHS_CNN, "epochs_run": res_cnn["epochs_run"],
    "best_epoch": res_cnn["best_epoch"], "elapsed_seconds": res_cnn["elapsed_seconds"],
    "history": res_cnn["history"], "val_id": bundle(cnn_val_id), "val_tta": bundle(cnn_val_tta),
}
RESULTS["cnn_noaug"] = {
    "epochs": EPOCHS_NOAUG, "best_epoch": res_noaug["best_epoch"], "elapsed_seconds": res_noaug["elapsed_seconds"],
    "history": res_noaug["history"], "val": bundle(noaug_val),
    "aug_at_equal_budget": {"epoch": EPOCHS_NOAUG, "val_acc": float(aug_at_budget["val_acc"]),
                            "val_macro_f1": float(aug_at_budget["val_macro_f1"]),
                            "val_weighted_f1": float(aug_at_budget["val_weighted_f1"])},
}
''')
