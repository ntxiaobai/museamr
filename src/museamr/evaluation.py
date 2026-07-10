from __future__ import annotations

import torch

from .metrics import compute_multilabel_metrics


@torch.no_grad()
def predict_batches(module, dataloader, device: str = "cpu") -> tuple[list[str], torch.Tensor, torch.Tensor]:
    module = module.to(device)
    module.eval()
    sample_ids = []
    logits = []
    labels = []
    for batch in dataloader:
        flat = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch["flat_table_tokens"].items()}
        output = module(flat, labels=None)
        sample_ids.extend(batch["sample_ids"])
        logits.append(output["logits"].detach().cpu())
        labels.append(batch["labels"].detach().cpu())
    return sample_ids, torch.cat(logits, dim=0), torch.cat(labels, dim=0)


def evaluate_batches(module, dataloader, device: str = "cpu") -> dict[str, float]:
    _sample_ids, logits, labels = predict_batches(module, dataloader, device=device)
    return compute_multilabel_metrics(labels, logits)
