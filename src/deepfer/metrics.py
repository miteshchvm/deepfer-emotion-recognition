"""Evaluation metrics: accuracy, precision/recall/F1, calibration, confusion, CIs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support,
                             top_k_accuracy_score)

from . import config as C


def compute_metrics(y_true, y_pred, y_prob=None, classes: list[str] | None = None) -> dict:
    """Full metric bundle for a set of predictions.

    Returns overall metrics, per-class precision/recall/F1/support, the confusion
    matrix, calibration statistics (when probabilities are supplied) and the most
    common off-diagonal confusions.
    """
    classes = classes or C.CLASSES
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    per_class = pd.DataFrame({
        "emotion": classes, "precision": p, "recall": r, "f1": f, "support": s.astype(int),
    })
    per_class["share"] = per_class["support"] / per_class["support"].sum()

    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j]),
                              "share_of_true": float(cm[i, j] / cm[i].sum())})
    pairs = sorted(pairs, key=lambda d: -d["count"])

    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[0]),
        "weighted_recall": float(precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[1]),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion": cm,
        "top_confusions": pairs[:12],
        "most_confused_true": pairs[0] if pairs else None,
    }
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        eps = 1e-12
        out["log_loss"] = float(log_loss(y_true, np.clip(y_prob, eps, 1), labels=list(range(len(classes)))))
        out["ece"] = expected_calibration_error(y_true, y_prob, n_bins=15)
        out["mean_confidence"] = float(y_prob.max(axis=1).mean())
        out["top2_accuracy"] = float(top_k_accuracy_score(y_true, y_prob, k=2, labels=list(range(len(classes)))))
        out["accuracy_when_confident_80"] = _accuracy_above(y_true, y_pred, y_prob, 0.80)
        out["coverage_when_confident_80"] = float((y_prob.max(axis=1) >= 0.80).mean())
    return out


def _accuracy_above(y_true, y_pred, y_prob, threshold: float) -> float:
    mask = y_prob.max(axis=1) >= threshold
    if not mask.any():
        return float("nan")
    return float((y_true[mask] == y_pred[mask]).mean())


def expected_calibration_error(y_true, y_prob, n_bins: int = 15) -> float:
    """ECE using equal-width confidence bins on the predicted (top-1) class."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def calibration_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Reliability-diagram data: count, mean confidence and accuracy per confidence bin."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    conf = y_prob.max(axis=1)
    pred = y_prob.argmax(axis=1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            rows.append({
                "bin_lo": lo, "bin_hi": hi, "n": int(mask.sum()),
                "mean_confidence": float(conf[mask].mean()),
                "accuracy": float((pred[mask] == y_true[mask]).mean()),
            })
    return pd.DataFrame(rows)


def bootstrap_ci(y_true, y_pred, metric: str = "accuracy", n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = C.SEED) -> tuple[float, float, float]:
    """Percentile bootstrap CI for accuracy or macro-F1 (resampling test images)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if metric == "accuracy":
            vals[b] = (y_true[idx] == y_pred[idx]).mean()
        elif metric == "macro_f1":
            vals[b] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
        else:
            raise ValueError(metric)
    point = float(vals.mean()) if False else float(accuracy_score(y_true, y_pred) if metric == "accuracy"
                                                     else f1_score(y_true, y_pred, average="macro", zero_division=0))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def bootstrap_paired_diff(y_true, pred_a, pred_b, n_boot: int = 2000, seed: int = C.SEED) -> dict:
    """Paired bootstrap of accuracy(pred_b) - accuracy(pred_a) on the same test images.

    Returns the observed difference plus a 95% percentile interval and the share of
    resamples in which ``pred_b`` is better (a stability check for model selection).
    """
    y_true = np.asarray(y_true, dtype=int)
    a = (np.asarray(pred_a) == y_true).astype(float)
    b = (np.asarray(pred_b) == y_true).astype(float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = b[idx].mean() - a[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(b.mean() - a.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_b_better": float((diffs > 0).mean())}


def summarize_metrics(metrics: dict, name: str) -> dict:
    """Flatten the scalar metrics of :func:`compute_metrics` into one comparison row."""
    row = {"model": name, "n": metrics["n"]}
    for k in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1",
              "weighted_precision", "weighted_recall", "weighted_f1", "log_loss", "ece",
              "mean_confidence", "top2_accuracy"):
        if k in metrics:
            row[k] = metrics[k]
    return row
