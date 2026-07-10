from __future__ import annotations

import torch

from museamr.metrics import compute_multilabel_metrics


def test_metrics_handle_missing_labels():
    labels = torch.tensor([[1.0, 0.0], [0.0, float("nan")], [1.0, 1.0]])
    logits = torch.tensor([[2.0, -1.0], [-2.0, 0.0], [1.0, 2.0]])
    metrics = compute_multilabel_metrics(labels, logits, ["a", "b"])
    assert "macro_auprc" in metrics
    assert "a_auroc" in metrics
