from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import pytorch_lightning as pl
import torch

from .metrics import compute_multilabel_metrics
from .model import MUSEAMR_EMBEDDING_DIM, MuseAMR
from .model_pe import MUSEAMR_PE_EMBEDDING_DIM, MuseAMRPE


class MuseAMRModule(pl.LightningModule):
    def __init__(
        self,
        model_version: str,
        mutation_names: list[str],
        type_vocab_size: int,
        num_labels: int,
        d_model: Optional[int] = None,
        num_heads: int = 8,
        dropout: float = 0.1,
        cnn_layers: int = 4,
        cnn_stride: int = 1,
        spotlight_top_k: int = 32,
        use_spotlight: bool = True,
        use_pos_embedding: bool = True,
        asl_gamma_pos: float = 0.0,
        asl_gamma_neg: float = 4.0,
        asl_margin: float = 0.05,
        init_bias: Optional[float] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        lr_scheduler: str = "reduce_on_plateau",
        warmup_steps: int = 0,
        cosine_t_max: Optional[int] = None,
        one_cycle_max_lr: Optional[float] = None,
        one_cycle_pct_start: float = 0.3,
        one_cycle_div_factor: float = 25.0,
        one_cycle_final_div_factor: float = 1e4,
        one_cycle_three_phase: bool = False,
        lr_scheduler_monitor: str = "val/loss",
        lr_scheduler_mode: str = "min",
        reduce_on_plateau_factor: float = 0.5,
        reduce_on_plateau_patience: int = 5,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
        pe_dim: Optional[int] = None,
        output_dir: str = "outputs",
    ):
        super().__init__()
        if model_version not in {"museamr", "museamr_pe"}:
            raise ValueError("model_version must be 'museamr' or 'museamr_pe'.")
        if d_model is None:
            d_model = (
                MUSEAMR_PE_EMBEDDING_DIM
                if model_version == "museamr_pe"
                else MUSEAMR_EMBEDDING_DIM
            )
        self.save_hyperparameters(ignore=["pretrained_embeddings"])
        model_cls = MuseAMR if model_version == "museamr" else MuseAMRPE
        kwargs = {}
        if model_version == "museamr_pe":
            kwargs["pe_dim"] = pe_dim
        self.model = model_cls(
            mutation_names=mutation_names,
            d_model=d_model,
            type_vocab_size=type_vocab_size,
            num_heads=num_heads,
            dropout=dropout,
            cnn_layers=cnn_layers,
            cnn_stride=cnn_stride,
            num_labels=num_labels,
            asl_gamma_pos=asl_gamma_pos,
            asl_gamma_neg=asl_gamma_neg,
            asl_margin=asl_margin,
            init_bias=init_bias,
            spotlight_top_k=spotlight_top_k,
            pretrained_embeddings=pretrained_embeddings,
            freeze_embeddings=freeze_embeddings,
            use_spotlight=use_spotlight,
            use_pos_embedding=use_pos_embedding,
            **kwargs,
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.output_dir = Path(output_dir)
        self.val_outputs = []
        self.test_outputs = []

    def forward(self, flat_table_tokens, labels=None, return_interpretation: bool = False):
        return self.model(
            flat_table_tokens=flat_table_tokens,
            label=labels,
            return_interpretation=return_interpretation,
        )

    def _step(self, batch, stage: str):
        output = self(batch["flat_table_tokens"], labels=batch["labels"])
        loss = output["loss"]
        self.log(
            f"{stage}/loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=len(batch["labels"]),
        )
        return loss, output

    def training_step(self, batch, batch_idx):
        loss, _output = self._step(batch, "train")
        return loss

    def validation_step(self, batch, batch_idx):
        loss, output = self._step(batch, "val")
        self.val_outputs.append(
            {"logits": output["logits"].detach().cpu(), "labels": batch["labels"].detach().cpu()}
        )
        return loss

    def test_step(self, batch, batch_idx):
        loss, output = self._step(batch, "test")
        self.test_outputs.append(
            {
                "sample_ids": batch["sample_ids"],
                "logits": output["logits"].detach().cpu(),
                "labels": batch["labels"].detach().cpu(),
            }
        )
        return loss

    def on_validation_epoch_end(self):
        if not self.val_outputs:
            return
        logits = torch.cat([item["logits"] for item in self.val_outputs], dim=0)
        labels = torch.cat([item["labels"] for item in self.val_outputs], dim=0)
        for name, value in compute_multilabel_metrics(labels, logits).items():
            self.log(f"val/{name}", value, prog_bar=name == "macro_auprc")
        self.val_outputs.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler_name = (self.hparams.lr_scheduler or "none").lower()
        if scheduler_name in {"none", "off", "false"}:
            return optimizer

        if scheduler_name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=self.hparams.lr_scheduler_mode,
                factor=self.hparams.reduce_on_plateau_factor,
                patience=self.hparams.reduce_on_plateau_patience,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.hparams.lr_scheduler_monitor,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }

        total_steps = self._estimated_total_steps()
        if scheduler_name == "one_cycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=self.hparams.one_cycle_max_lr or self.learning_rate,
                total_steps=total_steps,
                pct_start=self.hparams.one_cycle_pct_start,
                div_factor=self.hparams.one_cycle_div_factor,
                final_div_factor=self.hparams.one_cycle_final_div_factor,
                three_phase=self.hparams.one_cycle_three_phase,
                anneal_strategy="cos",
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
            }

        if scheduler_name not in {"warmup_cosine", "cosine"}:
            raise ValueError(
                "lr_scheduler must be one of: none, reduce_on_plateau, warmup_cosine, cosine, one_cycle."
            )

        warmup_steps = int(self.hparams.warmup_steps)
        cosine_t_max = self.hparams.cosine_t_max or total_steps

        def lr_lambda(current_step: int) -> float:
            if scheduler_name == "warmup_cosine" and current_step < warmup_steps:
                return float(current_step + 1) / float(max(1, warmup_steps))
            progress = (current_step - warmup_steps) / float(max(1, cosine_t_max - warmup_steps))
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1},
        }

    def _estimated_total_steps(self) -> int:
        try:
            total_steps = int(self.trainer.estimated_stepping_batches)
        except (AttributeError, RuntimeError, TypeError):
            total_steps = 0
        return max(1, total_steps)
