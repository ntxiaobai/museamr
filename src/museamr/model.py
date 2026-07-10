from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


MUSEAMR_EMBEDDING_DIM = 768


class SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        self.register_buffer("div_term", div_term)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pe = torch.zeros(x.shape + (self.d_model,), device=x.device, dtype=torch.float32)
        arg = x.unsqueeze(-1).float() * self.div_term
        pe[..., 0::2] = torch.sin(arg)
        pe[..., 1::2] = torch.cos(arg)
        return pe


class ResNet1DBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        dilation: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class SpotlightGating(nn.Module):
    def __init__(self, d_model: int, top_k: int = 32):
        super().__init__()
        self.top_k = top_k
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_indices: bool = False,
    ):
        scores = self.mlp(x)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1), 0.0)
        k = min(self.top_k, x.size(1))
        top_scores, top_indices = torch.topk(scores.squeeze(-1), k, dim=1)
        indices_expanded = top_indices.unsqueeze(-1).expand(x.size(0), k, x.size(-1))
        queries = torch.gather(x, 1, indices_expanded)
        if return_indices:
            return queries, top_scores, top_indices
        return queries, top_scores


class MuseAMR(nn.Module):
    def __init__(
        self,
        mutation_names: list[str],
        d_model: int = MUSEAMR_EMBEDDING_DIM,
        type_vocab_size: int = 100,
        num_heads: int = 8,
        dropout: float = 0.1,
        cnn_layers: int = 4,
        cnn_stride: int = 1,
        num_labels: int = 2,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 4.0,
        asl_margin: float = 0.05,
        init_bias: Optional[float] = None,
        spotlight_top_k: int = 32,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
        use_spotlight: bool = True,
        use_pos_embedding: bool = True,
    ):
        super().__init__()
        if not mutation_names:
            raise ValueError("mutation_names must contain at least one entry")
        self.mutation_names = mutation_names
        self.d_model = d_model
        self.num_labels = num_labels
        self.asl_gamma_pos = asl_gamma_pos
        self.asl_gamma_neg = asl_gamma_neg
        self.asl_margin = asl_margin
        self.use_pos_embedding = use_pos_embedding
        self.use_spotlight = bool(use_spotlight) and spotlight_top_k > 0

        self.type_embedding = nn.Embedding(type_vocab_size, d_model, padding_idx=0)
        self.name_embedding = nn.Embedding(len(mutation_names), d_model)
        if pretrained_embeddings is not None:
            if pretrained_embeddings.shape != self.name_embedding.weight.shape:
                raise ValueError(
                    "pretrained_embeddings shape must match "
                    f"{tuple(self.name_embedding.weight.shape)}"
                )
            self.name_embedding.weight.data.copy_(pretrained_embeddings)
            self.name_embedding.weight.requires_grad = not freeze_embeddings

        self.pos_embedding = SinusoidalPositionalEmbedding(d_model)
        self.val_proj = nn.Linear(1, d_model)
        self.encoder = nn.Sequential(
            OrderedDict(
                (
                    f"resnet_{i}",
                    ResNet1DBlock(
                        d_model,
                        d_model,
                        kernel_size=3,
                        stride=cnn_stride if i == 0 else 1,
                        dropout=dropout,
                    ),
                )
                for i in range(cnn_layers)
            )
        )
        self.spotlight = SpotlightGating(d_model, top_k=spotlight_top_k) if self.use_spotlight else None
        self.label_embeddings = nn.Parameter(torch.randn(num_labels, d_model))
        nn.init.orthogonal_(self.label_embeddings)
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.layer_norm_labels = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 1)
        if init_bias is not None:
            nn.init.constant_(self.classifier.bias, init_bias)

    def _base_embedding(self, flat_table_tokens: dict[str, Any]) -> torch.Tensor:
        if "esmc_embeddings" in flat_table_tokens:
            raise ValueError("MuseAMR does not accept PE/ESMC embeddings; use MuseAMRPE.")
        return self._embed_tokens(flat_table_tokens)

    def _embed_tokens(self, flat_table_tokens: dict[str, Any]) -> torch.Tensor:
        type_ids = flat_table_tokens["type_ids"]
        k_pos = flat_table_tokens["k_pos"]
        vals = flat_table_tokens["val"]
        name_ids = flat_table_tokens["name_ids"]
        h = self.type_embedding(type_ids) + self.val_proj(vals.unsqueeze(-1)) + self.name_embedding(name_ids)
        if self.use_pos_embedding:
            h = h + self.pos_embedding(k_pos)
        return h

    def _encode(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        position_map = torch.arange(mask.shape[1], device=mask.device)
        h = self.encoder(h.transpose(1, 2))
        if h.shape[2] != mask.shape[1]:
            ratio = max(1, mask.shape[1] // h.shape[2])
            mask = mask[:, ::ratio]
            position_map = position_map[::ratio]
            if mask.shape[1] > h.shape[2]:
                mask = mask[:, : h.shape[2]]
                position_map = position_map[: h.shape[2]]
        return h.transpose(1, 2), mask, position_map

    def forward(
        self,
        flat_table_tokens: dict[str, Any],
        label: Optional[torch.Tensor] = None,
        return_interpretation: bool = False,
    ) -> dict[str, Any]:
        h = self._base_embedding(flat_table_tokens)
        return self.forward_from_embeddings(h, flat_table_tokens, label, return_interpretation)

    def forward_from_embeddings(
        self,
        h: torch.Tensor,
        flat_table_tokens: dict[str, Any],
        label: Optional[torch.Tensor] = None,
        return_interpretation: bool = False,
    ) -> dict[str, Any]:
        mask = flat_table_tokens["token_padding_mask"]
        table_raw_features = flat_table_tokens.get("raw_features", [])
        h, mask, position_map = self._encode(h, mask)

        spotlight_scores = None
        spotlight_indices = None
        key_padding_mask = None
        if self.use_spotlight:
            if return_interpretation:
                queries_muts, spotlight_scores, spotlight_indices = self.spotlight(
                    h, mask=mask, return_indices=True
                )
            else:
                queries_muts, _ = self.spotlight(h, mask=mask)
        else:
            queries_muts = h
            key_padding_mask = mask

        label_queries = self.label_embeddings.unsqueeze(0).expand(h.size(0), -1, -1)
        attn_out, attn_weights = self.cross_attention(
            query=label_queries,
            key=queries_muts,
            value=queries_muts,
            key_padding_mask=key_padding_mask,
            need_weights=return_interpretation,
        )
        label_features = self.layer_norm_labels(label_queries + attn_out)
        logits = self.classifier(label_features).squeeze(-1)
        loss, loss_cls = self._loss(logits, label)

        output: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "loss_cls": loss_cls,
            "table_raw_features": table_raw_features,
        }
        if return_interpretation:
            output["interpretation"] = self._interpretation(
                spotlight_scores,
                spotlight_indices,
                attn_weights,
                key_padding_mask,
                position_map,
                table_raw_features,
                logits.size(0),
            )
        return output

    def _loss(
        self, logits: torch.Tensor, label: Optional[torch.Tensor]
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if label is None:
            return None, None
        if self.num_labels > 1 and label.dim() > 1 and label.shape[1] == self.num_labels:
            mask_labels = ~torch.isnan(label)
            safe_labels = torch.nan_to_num(label, nan=0.0)
            probs = torch.sigmoid(logits)
            loss_pos = safe_labels * torch.pow(1 - probs, self.asl_gamma_pos) * torch.log(
                probs.clamp(min=1e-6)
            )
            probs_shifted = (probs - self.asl_margin).clamp(min=1e-6, max=1.0 - 1e-6)
            loss_neg = (1 - safe_labels) * torch.pow(probs_shifted, self.asl_gamma_neg) * torch.log(
                1 - probs_shifted
            )
            masked_losses = -(loss_pos + loss_neg) * mask_labels.float()
            valid_count = mask_labels.sum()
            if valid_count == 0:
                loss_cls = logits.sum() * 0.0
            else:
                loss_cls = masked_losses.sum() / valid_count
        else:
            ce_loss = F.cross_entropy(logits, label, reduction="none")
            pt = torch.exp(-ce_loss)
            loss_cls = (torch.pow(1 - pt, self.asl_gamma_neg) * ce_loss).mean()
        return loss_cls, loss_cls

    def _interpretation(
        self,
        spotlight_scores: Optional[torch.Tensor],
        spotlight_indices: Optional[torch.Tensor],
        attn_weights: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        position_map: torch.Tensor,
        table_raw_features: Any,
        batch_size: int,
    ) -> dict[str, Any]:
        spotlight_raw_features = None
        spotlight_raw_indices = None
        if spotlight_indices is not None and isinstance(table_raw_features, list):
            spotlight_raw_features = []
            spotlight_raw_indices = []
            spotlight_indices_cpu = spotlight_indices.detach().cpu()
            position_map_cpu = position_map.detach().cpu()
            for b in range(batch_size):
                if b < len(table_raw_features) and isinstance(table_raw_features[b], list):
                    feats = table_raw_features[b]
                else:
                    feats = []
                mapped = []
                mapped_idx = []
                for idx in spotlight_indices_cpu[b].tolist():
                    raw_idx = (
                        int(position_map_cpu[int(idx)].item())
                        if 0 <= int(idx) < position_map_cpu.numel()
                        else -1
                    )
                    mapped_idx.append(raw_idx if raw_idx >= 0 else None)
                    mapped.append(feats[raw_idx] if 0 <= raw_idx < len(feats) else None)
                spotlight_raw_indices.append(mapped_idx)
                spotlight_raw_features.append(mapped)
        return {
            "use_spotlight": bool(self.use_spotlight),
            "spotlight_scores": spotlight_scores,
            "spotlight_indices": spotlight_indices,
            "spotlight_raw_features": spotlight_raw_features,
            "spotlight_raw_indices": spotlight_raw_indices,
            "attn_weights": attn_weights,
            "key_padding_mask": key_padding_mask,
        }
