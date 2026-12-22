"""Project-wide constants, paths and reproducibility settings for DeepFER."""
from __future__ import annotations

import os
import random
from pathlib import Path

# ----------------------------------------------------------------------------- identity
AUTHOR = "Mitesh Chavan"
DATE = "December 2026"
GITHUB_URL = "https://github.com/miteshchvm/deepfer-emotion-recognition"
VIDEO_PLACEHOLDER = "link to be added"
TITLE = "DeepFER: Facial Emotion Recognition Using Deep Learning"
COURSE = "MS in Computer Science: Machine Learning & AI Engineering, AlmaBetter, Module 11: Deep Learning for Computer Vision"
PROJECT_ID = 99

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "fer2013"
DATA_README = ROOT / "data" / "README.md"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"
DOCS_DIR = ROOT / "docs"
SLIDES_DIR = ROOT / "slides"
NOTEBOOKS_DIR = ROOT / "notebooks"
CACHE_DIR = ROOT / ".cache"

# Torch/torchvision caches (pretrained weights) live inside the project so that
# execution does not depend on the user-profile cache directory.
TORCH_HOME = CACHE_DIR / "torch"

# ----------------------------------------------------------------------------- task
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
EMOTION_EMOJI = {
    "angry": "😠", "disgust": "🤢", "fear": "😨", "happy": "😄",
    "neutral": "😐", "sad": "😢", "surprise": "😲",
}
# Human-readable labels for charts and reports (kept identical to folder names).
CLASS_DISPLAY = {c: c.capitalize() for c in CLASSES}

# FER2013 images are 48x48 single-channel JPEGs.
IMG_SIZE_NATIVE = 48
# Transfer-learning models see ImageNet-style 3-channel inputs upscaled to 96x96.
IMG_SIZE_TRANSFER = 96
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ----------------------------------------------------------------------------- seeds
SEED = 42
VAL_FRACTION = 0.10


def set_torch_home() -> None:
    """Point torch/torchvision caches at the project-local cache directory."""
    TORCH_HOME.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(TORCH_HOME))


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover
        pass
