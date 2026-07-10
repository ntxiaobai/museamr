from __future__ import annotations

import torch


@torch.no_grad()
def explain_attention(module, batch, device: str = "cpu") -> dict:
    module = module.to(device)
    module.eval()
    flat = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch["flat_table_tokens"].items()}
    return module(flat, labels=None, return_interpretation=True)
