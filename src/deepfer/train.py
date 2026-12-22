"""Training loops, prediction helpers and runtime utilities for DeepFER."""
from __future__ import annotations

import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config as C
from .data import build_transforms, make_loader, tta_view
from .metrics import compute_metrics


# ----------------------------------------------------------------------------- runtime
def pick_device(prefer: str | None = None) -> torch.device:
    """Choose CUDA when available, otherwise CPU (override with ``prefer``)."""
    if prefer:
        return torch.device(prefer)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_runtime(device: torch.device) -> dict:
    """Capture the hardware/software environment used for the reported metrics."""
    info = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_threads": int(torch.get_num_threads()),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


# ----------------------------------------------------------------------------- criterion / optimizer
def make_criterion(label_smoothing: float = 0.05, class_weights: np.ndarray | None = None,
                   device: torch.device | None = None) -> nn.Module:
    """Cross-entropy with optional label smoothing and inverse-frequency class weights."""
    w = None
    if class_weights is not None:
        w = torch.as_tensor(np.asarray(class_weights, dtype=np.float32))
        if device is not None:
            w = w.to(device)
    return nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)


def make_optimizer(model: nn.Module, arch: str, lr: float = 1e-3, weight_decay: float = 1e-4,
                   backbone_lr_mult: float = 0.1, head_lr: float | None = None) -> torch.optim.Optimizer:
    """AdamW with a lower learning rate for pretrained backbone weights.

    For the from-scratch CNN every parameter uses ``lr``.  For transfer models,
    ``head_lr`` (default ``lr``) applies to the classifier head, while trainable
    backbone layers use ``lr * backbone_lr_mult``.
    """
    if arch == "deepfer_cnn":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    head_names = ("fc", "classifier")
    head, backbone = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if name.split(".")[0] in head_names else backbone).append(p)
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": lr * backbone_lr_mult})
    if head:
        groups.append({"params": head, "lr": head_lr if head_lr is not None else lr})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


# ----------------------------------------------------------------------------- training loop
def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    epochs: int = 10,
    device: torch.device | str = "cuda",
    criterion: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    selection_metric: str = "macro_f1",
    patience: int = 4,
    seed: int = C.SEED,
    verbose: bool = True,
) -> dict:
    """Train ``model`` and keep the checkpoint with the best validation score.

    Returns
    -------
    dict with ``history`` (list of per-epoch dicts), ``best_state`` (CPU state
    dict), ``best_epoch``, ``best_score`` and ``selection_metric``.
    """
    device = torch.device(device)
    criterion = criterion or make_criterion()
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history: list[dict] = []
    best_score = -np.inf
    best_epoch = 0
    best_state = None
    stale = 0
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0
        correct = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(yb)
            seen += len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
        train_loss = running_loss / max(seen, 1)
        train_acc = correct / max(seen, 1)

        # validation
        val = evaluate_loader(model, val_loader, device, criterion=criterion)
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        rec = {
            "epoch": epoch,
            "lr": float(lr_now),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val["loss"]),
            "val_acc": float(val["accuracy"]),
            "val_macro_f1": float(val["macro_f1"]),
            "val_weighted_f1": float(val["weighted_f1"]),
            "seconds": float(time.perf_counter() - t0),
        }
        history.append(rec)
        score = rec[f"val_{selection_metric}"]
        improved = score > best_score + 1e-6
        if improved:
            best_score, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if verbose:
            mark = " *" if improved else ""
            print(
                f"epoch {epoch:02d}/{epochs} | train_loss {rec['train_loss']:.4f} acc {rec['train_acc']:.3f} | "
                f"val_loss {rec['val_loss']:.4f} acc {rec['val_acc']:.3f} macroF1 {rec['val_macro_f1']:.3f} | "
                f"{rec['seconds']:.0f}s{mark}"
            )
        if stale >= patience:
            if verbose:
                print(f"early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": float(best_score),
        "selection_metric": selection_metric,
        "elapsed_seconds": float(time.perf_counter() - t_start),
        "epochs_run": len(history),
    }


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device: torch.device, criterion: nn.Module | None = None) -> dict:
    """Run inference on a loader and return loss + full metric bundle."""
    model.eval()
    device = torch.device(device)
    ys, probs, losses, seen = [], [], 0.0, 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        if criterion is not None:
            losses += criterion(logits, yb).item() * len(yb)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(yb.cpu().numpy())
        seen += len(yb)
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)
    y_pred = y_prob.argmax(axis=1)
    m = compute_metrics(y_true, y_pred, y_prob)
    if criterion is not None:
        m["loss"] = float(losses / max(seen, 1))
    return m


@torch.no_grad()
def predict_frame(
    model: nn.Module,
    frame: pd.DataFrame,
    kind: str,
    *,
    image_size: int | None = None,
    device: torch.device | str = "cuda",
    tta: tuple[str, ...] = ("id",),
    batch_size: int = 256,
    num_workers: int = 0,
    return_tta_variance: bool = False,
    return_views: bool = False,
):
    """Predict class probabilities for every row in ``frame``.

    If ``tta`` contains several views (e.g. ``("id", "flip")``) the softmax
    probabilities are averaged across views.  Returns ``(y_prob, y_true, paths)``
    and optionally the per-view probability std (a cheap uncertainty signal).
    """
    model.eval()
    device = torch.device(device)
    views = []
    for mode in tta:
        tf = build_transforms(kind, train=False, image_size=image_size) if mode == "id" else _tta_transform(kind, image_size, mode)
        loader = make_loader(frame, tf, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        ps = []
        for xb, _ in loader:
            logits = model(xb.to(device, non_blocking=True))
            ps.append(torch.softmax(logits, dim=1).cpu().numpy())
        views.append(np.concatenate(ps))
    prob = np.mean(views, axis=0)
    y_true = frame["label_idx"].to_numpy(dtype=int)
    paths = frame["rel_path"].tolist()
    if return_views:
        return {"prob": prob, "views": {mode: v for mode, v in zip(tta, views)},
                "y_true": y_true, "paths": paths}
    if return_tta_variance:
        return prob, y_true, paths, np.std(np.stack(views), axis=0)
    return prob, y_true, paths


def _tta_transform(kind: str, image_size: int | None, mode: str):
    return tta_view(kind, image_size=image_size, mode=mode)
