from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def roc_upper_left_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Return the threshold whose ROC point is closest to (FPR=0, TPR=1)."""
    if len(np.unique(labels)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    finite = np.isfinite(thresholds)
    if not np.any(finite):
        return 0.5
    distances = np.square(fpr[finite]) + np.square(1.0 - tpr[finite])
    return float(thresholds[finite][int(np.argmin(distances))])


def compute_multilabel_metrics(
    y_true: torch.Tensor | np.ndarray,
    y_logits: torch.Tensor | np.ndarray,
    label_names: Optional[list[str]] = None,
) -> dict[str, float]:
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_logits, torch.Tensor):
        y_logits = y_logits.detach().cpu().numpy()
    scores = 1.0 / (1.0 + np.exp(-y_logits))
    metrics: dict[str, float] = {}
    aurocs = []
    auprcs = []
    for i in range(y_true.shape[1]):
        name = label_names[i] if label_names and i < len(label_names) else f"label_{i}"
        mask = ~np.isnan(y_true[:, i])
        if not np.any(mask) or len(np.unique(y_true[mask, i])) < 2:
            metrics[f"{name}_auroc"] = float("nan")
            metrics[f"{name}_auprc"] = float("nan")
            continue
        auroc = roc_auc_score(y_true[mask, i], scores[mask, i])
        auprc = average_precision_score(y_true[mask, i], scores[mask, i])
        metrics[f"{name}_auroc"] = float(auroc)
        metrics[f"{name}_auprc"] = float(auprc)
        aurocs.append(auroc)
        auprcs.append(auprc)
    metrics["macro_auroc"] = float(np.mean(aurocs)) if aurocs else float("nan")
    metrics["macro_auprc"] = float(np.mean(auprcs)) if auprcs else float("nan")
    flat_mask = ~np.isnan(y_true)
    if np.any(flat_mask) and len(np.unique(y_true[flat_mask])) >= 2:
        metrics["micro_auroc"] = float(roc_auc_score(y_true[flat_mask], scores[flat_mask]))
        metrics["micro_auprc"] = float(average_precision_score(y_true[flat_mask], scores[flat_mask]))
    else:
        metrics["micro_auroc"] = float("nan")
        metrics["micro_auprc"] = float("nan")
    return metrics
