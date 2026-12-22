"""Dataset inventory, integrity/leakage audits, stratified splits, transforms and loaders.

The FER2013 folder layout is::

    data/fer2013/train/<emotion>/<id>.jpg        28,821 images (training folder)
    data/fer2013/validation/<emotion>/<id>.jpg    7,066 images (used as the test set)

Design decisions
----------------
* The ``validation`` folder is held out as the **test set** and is never
  used for model selection.  The ``train`` folder is deduplicated by exact
  file hash and then split 90/10 (stratified) into train/validation.
* FER2013 contains exact duplicate images, some of which cross the
  train/test boundary.  We quantify this in :func:`leakage_audit` and report a
  second "leakage-audited" test score that excludes test images seen in training.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from . import config as C


# ----------------------------------------------------------------------------- inventory
def scan_dataset(data_dir: Path | None = None) -> pd.DataFrame:
    """Return one row per image with relative path, split, label and filename id."""
    data_dir = Path(data_dir or C.DATA_DIR)
    rows: list[tuple[str, str, str, str]] = []
    for split in ("train", "validation"):
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing dataset folder: {split_dir}")
        for label in C.CLASSES:
            label_dir = split_dir / label
            if not label_dir.exists():
                raise FileNotFoundError(f"Missing class folder: {label_dir}")
            for p in sorted(label_dir.glob("*.jpg")):
                rows.append((p.relative_to(C.ROOT).as_posix(), split, label, p.stem))
    df = pd.DataFrame(rows, columns=["rel_path", "split", "label", "image_id"])
    df["label_idx"] = df["label"].map(C.CLASS_TO_IDX).astype(int)
    df["abs_path"] = df["rel_path"].map(lambda r: str(C.ROOT / r))
    return df


# ----------------------------------------------------------------------------- hashes
def file_hash(path: str, algo: str = "md5") -> str:
    """Content hash of a file (MD5 is used only as a duplicate key, not for security)."""
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(path: str | Path, size: int = 8) -> int:
    """64-bit difference hash: coarse perceptual fingerprint of a grayscale image."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).reshape(-1)
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount64(x: np.ndarray) -> np.ndarray:
    """Vectorised 64-bit popcount via an 8-bit lookup table."""
    total = np.zeros(x.shape, dtype=np.uint8)
    for shift in range(0, 64, 8):
        total = total + _POPCOUNT[(x >> np.uint64(shift)) & np.uint64(0xFF)]
    return total


# ----------------------------------------------------------------------------- integrity audit
def image_integrity(df: pd.DataFrame) -> pd.DataFrame:
    """Verify every JPEG decodes cleanly and measure size, mode, brightness and contrast."""
    records: list[dict] = []
    for rel, p in zip(df["rel_path"], df["abs_path"]):
        try:
            with Image.open(p) as im:
                im.verify()  # structural check (truncated / corrupt data)
            with Image.open(p) as im:
                arr = np.asarray(im, dtype=np.float32)
                w, h = im.size
                mode = im.mode
            records.append({
                "rel_path": rel,
                "width": w, "height": h, "mode": mode,
                "pixel_mean": float(arr.mean()),
                "pixel_std": float(arr.std()),
                "min_pixel": float(arr.min()),
                "max_pixel": float(arr.max()),
                "ok": True, "error": "",
            })
        except Exception as exc:  # pragma: no cover - defensive
            records.append({
                "rel_path": rel,
                "width": 0, "height": 0, "mode": "",
                "pixel_mean": float("nan"), "pixel_std": float("nan"),
                "min_pixel": float("nan"), "max_pixel": float("nan"),
                "ok": False, "error": repr(exc)[:200],
            })
    return pd.DataFrame(records)


def duplicate_audit(df: pd.DataFrame, integrity: pd.DataFrame | None = None) -> dict:
    """Exact-duplicate and cross-split leakage statistics.

    Returns a dictionary of counts plus the per-image keys needed downstream.
    """
    out = df.copy()
    out["md5"] = [file_hash(p) for p in out["abs_path"]]
    if integrity is not None:
        out = out.merge(integrity[["rel_path", "pixel_mean", "pixel_std"]], on="rel_path", how="left")

    dup_mask = out.duplicated("md5", keep=False)
    n_groups = int(out.loc[dup_mask, "md5"].nunique())
    n_dup_files = int(dup_mask.sum())
    n_removed_unique = int(len(out) - out["md5"].nunique())

    grp = out.groupby("md5")
    spans = grp["split"].nunique()
    labels_n = grp["label"].nunique()
    n_cross_groups = int((spans > 1).sum())
    n_conflict_groups = int((labels_n > 1).sum())

    train_md5 = set(out.loc[out["split"] == "train", "md5"])
    val = out[out["split"] == "validation"]
    seen_in_train = val["md5"].isin(train_md5)

    # Train-pool dedupe: keep the first occurrence of each content hash.
    train_pool = out[out["split"] == "train"].sort_values(["label", "rel_path"])
    train_dedup = train_pool.drop_duplicates("md5", keep="first").copy()

    stats = {
        "total_files": int(len(out)),
        "train_files": int((out["split"] == "train").sum()),
        "test_files": int((out["split"] == "validation").sum()),
        "unique_md5": int(out["md5"].nunique()),
        "duplicate_files": n_dup_files,
        "duplicate_groups": n_groups,
        "duplicate_rate": n_dup_files / len(out),
        "redundant_copies": n_removed_unique,
        "redundant_rate": n_removed_unique / len(out),
        "cross_split_groups": n_cross_groups,
        "conflicting_label_groups": n_conflict_groups,
        "train_pool_unique": int(len(train_dedup)),
        "train_removed_by_dedupe": int(len(train_pool) - len(train_dedup)),
        "test_exact_seen_in_train": int(seen_in_train.sum()),
        "test_exact_seen_rate": float(seen_in_train.mean()),
        "test_clean_n": int((~seen_in_train).sum()),
        "test_internal_duplicate_files": int(val["md5"].duplicated(keep=False).sum()),
        "test_unique_md5": int(val["md5"].nunique()),
    }
    stats["seen_by_class"] = (
        val.assign(seen=seen_in_train.values)
        .groupby("label")
        .agg(n=("seen", "size"), seen=("seen", "sum"), seen_rate=("seen", "mean"))
        .reindex(C.CLASSES)
        .reset_index()
        .to_dict(orient="records")
    )
    return {"stats": stats, "frame": out, "train_dedup": train_dedup, "seen_in_train": seen_in_train}


def near_duplicate_audit(frame: pd.DataFrame, test_split: str = "validation",
                         max_dist: int = 6) -> dict:
    """Nearest dHash neighbour in the training pool for every test image.

    dHash is deliberately conservative at 48x48: it is used as supporting evidence
    only.  ``max_dist`` bounds which neighbours are exported for review.
    """
    f = frame.copy()
    f["dhash"] = [dhash(p) for p in f["abs_path"]]
    tr = f[f["split"] == "train"].reset_index(drop=True)
    te = f[f["split"] == test_split].reset_index(drop=True)
    tr_h = tr["dhash"].to_numpy(dtype=np.uint64)
    te_h = te["dhash"].to_numpy(dtype=np.uint64)

    best = np.full(len(te), 99, dtype=np.int16)
    best_idx = np.full(len(te), -1, dtype=np.int64)
    chunk = 1000
    for i in range(0, len(te), chunk):
        d = _popcount64(te_h[i:i + chunk, None] ^ tr_h[None, :])
        j = d.argmin(axis=1)
        best[i:i + chunk] = d[np.arange(len(j)), j]
        best_idx[i:i + chunk] = j

    te["nn_dist"] = best
    te["nn_train_path"] = tr.loc[best_idx, "rel_path"].to_numpy()
    te["nn_train_label"] = tr.loc[best_idx, "label"].to_numpy()
    te["nn_same_label"] = (te["label"] == te["nn_train_label"]).to_numpy()

    stats = {
        "test_n": int(len(te)),
        "counts": {int(t): int((best <= t).sum()) for t in range(max_dist + 1)},
        "rates": {int(t): float((best <= t).mean()) for t in range(max_dist + 1)},
        "same_label_rate": {int(t): float(te.loc[te["nn_dist"] <= t, "nn_same_label"].mean()) if (te["nn_dist"] <= t).any() else float("nan") for t in range(max_dist + 1)},
        "median_nn_dist": float(np.median(best)),
    }
    return {"stats": stats, "frame": te}


# ----------------------------------------------------------------------------- splits
def make_splits(df: pd.DataFrame, seed: int = C.SEED, val_fraction: float = C.VAL_FRACTION) -> dict:
    """Build train/validation/test frames.

    * Training pool = supplied train folder, deduplicated by exact MD5.
    * Train/validation = stratified random split of the deduplicated training pool.
    * Test = supplied validation folder (untouched, including its duplicates) plus a
      ``seen_in_train`` flag so a leakage-audited subset can be scored.
    """
    train_pool = df[df["split"] == "train"].sort_values(["label", "rel_path"]).reset_index(drop=True)
    test = df[df["split"] == "validation"].sort_values(["label", "rel_path"]).reset_index(drop=True)

    dedup = train_pool.drop_duplicates("md5", keep="first").reset_index(drop=True)
    tr, va = train_test_split(
        dedup, test_size=val_fraction, random_state=seed, stratify=dedup["label"]
    )
    tr = tr.sort_values(["label", "rel_path"]).reset_index(drop=True)
    va = va.sort_values(["label", "rel_path"]).reset_index(drop=True)

    train_md5 = set(tr["md5"])
    test = test.copy()
    test["seen_in_train"] = test["md5"].isin(train_md5)
    va = va.copy()
    va["seen_in_train"] = False

    tr["subset"] = "train"
    va["subset"] = "validation"
    test["subset"] = "test"
    splits = pd.concat([tr, va, test], ignore_index=True)
    return {
        "train": tr, "val": va, "test": test, "all": splits,
        "sizes": {"train": len(tr), "val": len(va), "test": len(test)},
    }


# ----------------------------------------------------------------------------- transforms
def build_transforms(kind: str = "cnn", train: bool = True, image_size: int | None = None):
    """Augmentation / preprocessing pipelines.

    kind = ``cnn``      : 48x48 grayscale, [-1, 1] normalisation, light augmentation.
    kind = ``transfer`` : 48x48 -> 96x96 RGB (replicated), ImageNet normalisation,
                          stronger affine/brightness augmentation for fine-tuning.
    """
    from torchvision import transforms as T

    if kind == "cnn":
        size = image_size or C.IMG_SIZE_NATIVE
        if train:
            return T.Compose([
                T.Grayscale(num_output_channels=1),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.92, 1.08), shear=4),
                T.ColorJitter(brightness=0.25, contrast=0.25),
                T.Resize((size, size)),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]),
                T.RandomErasing(p=0.20, scale=(0.02, 0.10), value=0.0),
            ])
        return T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])

    if kind == "transfer":
        size = image_size or C.IMG_SIZE_TRANSFER
        if train:
            return T.Compose([
                T.Grayscale(num_output_channels=3),
                T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.94, 1.06), shear=3),
                T.ColorJitter(brightness=0.20, contrast=0.20),
                T.ToTensor(),
                T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
                T.RandomErasing(p=0.15, scale=(0.02, 0.08), value=0.0),
            ])
        return T.Compose([
            T.Grayscale(num_output_channels=3),
            T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.ToTensor(),
            T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
        ])

    if kind == "plain":
        # No augmentation and no random erasing: used for the augmentation ablation.
        size = image_size or C.IMG_SIZE_NATIVE
        return T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize([0.5], [0.5]),
        ])

    raise ValueError(f"Unknown transform kind: {kind}")


def tta_view(kind: str, image_size: int | None = None, mode: str = "flip"):
    """Deterministic test-time augmentation view (``id`` or ``flip``)."""
    from torchvision import transforms as T

    if kind == "cnn":
        size = image_size or C.IMG_SIZE_NATIVE
        base = [T.Grayscale(num_output_channels=1), T.Resize((size, size))]
        norm = T.Normalize([0.5], [0.5])
    else:
        size = image_size or C.IMG_SIZE_TRANSFER
        base = [T.Grayscale(num_output_channels=3),
                T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True)]
        norm = T.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD)
    ops = list(base)
    if mode == "flip":
        ops.append(T.RandomHorizontalFlip(p=1.0))
    elif mode != "id":
        raise ValueError(mode)
    return T.Compose(ops + [T.ToTensor(), norm])


class FERDataset:
    """Minimal map-style dataset over a split frame with a transform."""

    def __init__(self, frame: pd.DataFrame, transform):
        self.paths = frame["abs_path"].tolist()
        self.labels = frame["label_idx"].to_numpy(dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            # Every transform starts with Grayscale(num_output_channels=1|3), so a
            # consistent RGB source works for both the CNN and transfer pipelines.
            x = self.transform(im.convert("RGB"))
        return x, int(self.labels[i])


def make_loader(frame: pd.DataFrame, transform, batch_size: int = 128, shuffle: bool = False,
                num_workers: int = 0, seed: int = C.SEED):
    """Build a DataLoader.  ``num_workers=0`` is the default because the notebook
    kernel and ad-hoc scripts on Windows cannot safely spawn worker processes."""
    from torch.utils.data import DataLoader

    ds = FERDataset(frame, transform)
    gen = None
    if shuffle:
        import torch

        gen = torch.Generator()
        gen.manual_seed(seed)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0, generator=gen,
        drop_last=False,
    )


def class_weights(frame: pd.DataFrame) -> np.ndarray:
    """Inverse-frequency class weights normalised to mean 1 (for weighted cross-entropy)."""
    counts = frame["label"].value_counts().reindex(C.CLASSES).fillna(0).to_numpy(dtype=np.float64)
    w = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return (w / w.mean()).astype(np.float32)
