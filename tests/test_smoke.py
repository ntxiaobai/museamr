from __future__ import annotations

from pathlib import Path

import torch
import yaml

from museamr.data import create_dataloader
from museamr.module import MuseAMRModule


def test_public_configs_use_paper_model_dimensions():
    museamr = yaml.safe_load(Path("configs/museamr.yaml").read_text(encoding="utf-8"))
    museamr_pe = yaml.safe_load(Path("configs/museamr_pe.yaml").read_text(encoding="utf-8"))
    assert museamr["model"]["d_model"] == 768
    assert museamr_pe["model"]["d_model"] == 960


def test_module_training_step_smoke():
    loader, dataset = create_dataloader(
        "examples/data.jsonl",
        "examples/metadata.json",
        "examples/splits.json",
        fold=0,
        split="train",
        batch_size=2,
    )
    module = MuseAMRModule(
        model_version="museamr",
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        num_labels=3,
        d_model=16,
        num_heads=4,
        cnn_layers=1,
    )
    loss = module.training_step(next(iter(loader)), 0)
    assert loss is not None


def test_module_configures_reduce_on_plateau_scheduler():
    _loader, dataset = create_dataloader(
        "examples/data.jsonl",
        "examples/metadata.json",
        "examples/splits.json",
        fold=0,
        split="train",
        batch_size=2,
    )
    module = MuseAMRModule(
        model_version="museamr",
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        num_labels=3,
        d_model=16,
        num_heads=4,
        cnn_layers=1,
        lr_scheduler="reduce_on_plateau",
    )
    config = module.configure_optimizers()
    assert isinstance(config["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.ReduceLROnPlateau)
    assert config["lr_scheduler"]["monitor"] == "val/loss"
