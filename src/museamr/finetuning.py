from __future__ import annotations

import copy
import random
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import museamr_collate_fn


TRANSFER_TRAINABLE_TOKENS = (
    "label_embeddings",
    "cross_attention",
    "layer_norm_labels",
    "classifier",
)


FROZEN_BACKBONE_TOKENS = (
    "type_embedding",
    "name_embedding",
    "pos_embedding",
    "val_proj",
    "encoder",
    "spotlight",
)


class ValidationAugmentedCollateFn:
    """Validation-data augmentation by shuffling mutation token order."""

    def __init__(self, augment_ratio: int = 1):
        self.augment_ratio = augment_ratio

    def __call__(self, batch):
        augmented_batch = []
        for item in batch:
            augmented_batch.append(item)
            for _ in range(self.augment_ratio):
                new_item = copy.deepcopy(item)
                tokens = new_item["flat_table_tokens"]
                length = len(tokens["type_ids"])
                if length > 1:
                    indices = list(range(length))
                    random.shuffle(indices)
                    tokens["type_ids"] = [tokens["type_ids"][i] for i in indices]
                    tokens["k_pos"] = [tokens["k_pos"][i] for i in indices]
                    tokens["vals"] = [tokens["vals"][i] for i in indices]
                    tokens["name_ids"] = [tokens["name_ids"][i] for i in indices]
                    if "raw_features" in tokens:
                        tokens["raw_features"] = [tokens["raw_features"][i] for i in indices]
                    if "esmc_embeddings" in tokens:
                        tokens["esmc_embeddings"] = [tokens["esmc_embeddings"][i] for i in indices]
                augmented_batch.append(new_item)
        return museamr_collate_fn(augmented_batch)


class FreezeStrategy:
    """Parameter freezing strategies used by MuseAMR transfer/fine-tuning."""

    @staticmethod
    def freeze_backbone_only(model: nn.Module) -> None:
        """Freeze embeddings, residual encoder, and Spotlight; train label-attention region."""
        for param in model.parameters():
            param.requires_grad = False

        frozen_modules = (
            "type_embedding",
            "name_embedding",
            "pos_embedding",
            "val_proj",
            "encoder",
            "spotlight",
        )
        for module_name in frozen_modules:
            module = getattr(model, module_name, None)
            if module is not None:
                module.eval()

        model.label_embeddings.requires_grad = True
        for param in model.cross_attention.parameters():
            param.requires_grad = True
        for param in model.layer_norm_labels.parameters():
            param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True

    @staticmethod
    def freeze_all_except_cross_attention(model: nn.Module) -> None:
        """Freeze all parameters except cross-attention, label norm, and label embeddings."""
        for param in model.parameters():
            param.requires_grad = False
        model.label_embeddings.requires_grad = True
        for param in model.cross_attention.parameters():
            param.requires_grad = True
        for param in model.layer_norm_labels.parameters():
            param.requires_grad = True


def freeze_backbone(module: nn.Module, train_label_head: bool = True) -> None:
    """Compatibility wrapper used by scripts/finetune.py."""
    model = getattr(module, "model", module)
    if train_label_head:
        FreezeStrategy.freeze_backbone_only(model)
    else:
        for param in model.parameters():
            param.requires_grad = False


def freeze_backbone_eval_modules(module: nn.Module) -> None:
    """Keep frozen embedding/residual/gating modules in eval mode during transfer."""
    model = getattr(module, "model", module)
    for child_name, child in model.named_children():
        if any(token == child_name or token in child_name for token in FROZEN_BACKBONE_TOKENS):
            child.eval()


def trainable_parameter_names(module: nn.Module) -> list[str]:
    return [name for name, parameter in module.named_parameters() if parameter.requires_grad]


def expand_label_embeddings(
    model: nn.Module,
    old_num_labels: int,
    new_num_labels: int,
    device: str | torch.device = "cuda",
) -> nn.Module:
    """Expand MuseAMR label embeddings for new labels while preserving old rows."""
    if new_num_labels <= old_num_labels:
        return model

    old_emb = model.label_embeddings
    dim = old_emb.shape[1]
    new_emb = nn.Parameter(torch.randn(new_num_labels, dim, device=device))
    nn.init.orthogonal_(new_emb)
    with torch.no_grad():
        new_emb.data[:old_num_labels] = old_emb.data[:old_num_labels]
    model.label_embeddings = new_emb
    model.num_labels = new_num_labels
    return model


class FineTuner:
    """Reusable fine-tuning loop for MuseAMR inner models."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cuda",
        lr: float = 1e-4,
        freeze_strategy: Literal["backbone_only", "all_except_cross_attention"] = "backbone_only",
    ):
        self.model = model
        self.device = device
        self.lr = lr

        if freeze_strategy == "backbone_only":
            FreezeStrategy.freeze_backbone_only(self.model)
        elif freeze_strategy == "all_except_cross_attention":
            FreezeStrategy.freeze_all_except_cross_attention(self.model)
        else:
            raise ValueError(f"Unknown freeze strategy: {freeze_strategy}")

        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.lr,
        )

    def train_epoch(self, train_loader: DataLoader, epoch: int, total_epochs: int) -> float:
        self.model.train()
        epoch_loss = 0.0
        steps = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{total_epochs}")

        for batch in pbar:
            flat_table_tokens = batch["flat_table_tokens"]
            for key, value in flat_table_tokens.items():
                if isinstance(value, torch.Tensor):
                    flat_table_tokens[key] = value.to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            output = self.model(flat_table_tokens=flat_table_tokens, label=labels)
            loss = output["loss"]
            if loss is None or torch.isnan(loss):
                continue

            loss.backward()
            self.optimizer.step()
            epoch_loss += loss.item()
            steps += 1
            pbar.set_postfix({"loss": loss.item()})

        return epoch_loss / steps if steps > 0 else 0.0

    def fit(self, train_loader: DataLoader, epochs: int) -> list[float]:
        losses = []
        for epoch in range(epochs):
            avg_loss = self.train_epoch(train_loader, epoch, epochs)
            losses.append(avg_loss)
            print(f"Epoch {epoch + 1} Average Loss: {avg_loss:.4f}")
        return losses
