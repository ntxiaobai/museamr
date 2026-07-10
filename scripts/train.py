from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import save_artifact
from museamr.data import create_dataloader
from museamr.module import MuseAMRModule
from museamr.pe_data import create_pe_dataloader

torch.set_float32_matmul_precision("medium")


def build_loggers(config: dict, output_dir: Path):
    logging_config = config.get("logging", {})
    loggers = []
    if logging_config.get("tensorboard", {}).get("enabled", True):
        loggers.append(TensorBoardLogger(save_dir=output_dir, name="tensorboard"))
    if logging_config.get("wandb", {}).get("enabled", False):
        try:
            from pytorch_lightning.loggers import WandbLogger
        except ImportError as exc:
            raise ImportError("W&B logging requested but wandb is not installed.") from exc
        loggers.append(
            WandbLogger(
                project=logging_config["wandb"].get("project", "MuseAMR"),
                name=logging_config["wandb"].get("name"),
                save_dir=str(output_dir),
                config=config,
            )
        )
    if logging_config.get("swanlab", {}).get("enabled", False):
        try:
            from swanlab.integration.pytorch_lightning import SwanLabLogger
        except ImportError as exc:
            raise ImportError("SwanLab logging requested but swanlab is not installed.") from exc
        loggers.append(
            SwanLabLogger(
                project=logging_config["swanlab"].get("project", "MuseAMR"),
                experiment_name=logging_config["swanlab"].get("experiment_name"),
                config=config,
                mode=logging_config["swanlab"].get("mode", "local"),
            )
        )
    return loggers if loggers else False


def load_glove_embeddings(
    embeddings_path: str | Path | None,
    mutation_names: list[str],
    d_model: int,
    vocab_path: str | Path | None = None,
) -> torch.Tensor | None:
    """Load GloVe mutation-name embeddings and align them to this run's vocabulary."""
    if embeddings_path is None:
        return None

    pt_path = Path(embeddings_path)
    vocab_file = Path(vocab_path) if vocab_path else pt_path.parent / "glove_vocab.json"
    if not pt_path.exists() or not vocab_file.exists():
        print(f"Warning: GloVe files not found at {pt_path} and {vocab_file}; using random embeddings.")
        return None

    glove_weights = torch.load(pt_path, map_location="cpu")
    if isinstance(glove_weights, dict):
        for key in ("embeddings", "weight", "weights"):
            if key in glove_weights:
                glove_weights = glove_weights[key]
                break
    if not torch.is_tensor(glove_weights):
        raise TypeError("GloVe embedding file must contain a tensor or a dict with an embedding tensor.")
    glove_weights = glove_weights.float()
    if glove_weights.ndim != 2:
        raise ValueError("GloVe embeddings must be a 2D tensor.")
    if glove_weights.shape[1] != d_model:
        raise ValueError(
            f"GloVe embedding dim {glove_weights.shape[1]} does not match model d_model {d_model}."
        )

    glove_vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    if isinstance(glove_vocab, dict):
        glove_name_to_idx = {name: int(idx) for name, idx in glove_vocab.items()}
    else:
        glove_name_to_idx = {name: idx for idx, name in enumerate(glove_vocab)}

    aligned_embeddings = torch.randn(len(mutation_names), d_model) * 0.02
    hit_count = 0
    for idx, name in enumerate(mutation_names):
        glove_idx = glove_name_to_idx.get(name)
        if glove_idx is None:
            continue
        aligned_embeddings[idx] = glove_weights[glove_idx]
        hit_count += 1
    print(
        "Aligned GloVe embeddings for "
        f"{hit_count}/{len(mutation_names)} mutation names ({hit_count / max(1, len(mutation_names)):.1%})."
    )
    return aligned_embeddings


def build_callbacks(config: dict, output_dir: Path, enable_lr_monitor: bool = True):
    training_config = config["training"]
    checkpoint_config = training_config.get("checkpoint", {})
    monitor = checkpoint_config.get("monitor", training_config.get("monitor", "val/loss"))
    mode = checkpoint_config.get("mode", training_config.get("monitor_mode", "min"))

    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="best-{epoch:02d}-{val_loss:.4f}",
        monitor=monitor,
        mode=mode,
        save_top_k=checkpoint_config.get("save_top_k", 1),
        save_last=checkpoint_config.get("save_last", False),
    )
    callbacks = [checkpoint]

    early_config = training_config.get("early_stopping", {})
    if early_config.get("enabled", True):
        callbacks.append(
            EarlyStopping(
                monitor=early_config.get("monitor", monitor),
                patience=early_config.get("patience", 20),
                mode=early_config.get("mode", mode),
                verbose=early_config.get("verbose", True),
            )
        )
    if enable_lr_monitor and config.get("logging", {}).get("lr_monitor", {}).get("enabled", True):
        callbacks.append(LearningRateMonitor(logging_interval="epoch"))
    return checkpoint, callbacks


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MuseAMR or MuseAMR(PE).")
    parser.add_argument("--config", default="configs/museamr.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--pretrained-embeddings", default=None, help="Path to GloVe embedding tensor (.pt).")
    parser.add_argument("--glove-vocab", default=None, help="Optional path to the GloVe vocabulary JSON.")
    parser.add_argument(
        "--freeze-embeddings",
        action="store_true",
        help="Freeze the mutation-name embedding layer.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_version = config["model"].get("model_version", "museamr")
    pl.seed_everything(int(config.get("seed", 42)) + args.fold)

    data_config = config["data"]
    loader_fn = create_pe_dataloader if model_version == "museamr_pe" else create_dataloader
    common_loader_args = dict(
        data_path=data_config["data_path"],
        metadata_path=data_config["metadata_path"],
        splits_path=data_config["splits_path"],
        fold=args.fold,
        batch_size=config["training"]["batch_size"],
        num_workers=data_config.get("num_workers", 0),
        pin_memory=False,
        num_labels=data_config["num_labels"],
    )
    if model_version == "museamr_pe":
        common_loader_args["pe_path"] = data_config["pe_path"]
    train_loader, train_dataset = loader_fn(split="train", shuffle=True, **common_loader_args)
    val_loader, _val_dataset = loader_fn(
        split="val",
        shuffle=False,
        mutation_vocab=train_dataset.mutation_vocab,
        type_vocab=train_dataset.type_vocab,
        **common_loader_args,
    )
    test_loader, _test_dataset = loader_fn(
        split="test",
        shuffle=False,
        mutation_vocab=train_dataset.mutation_vocab,
        type_vocab=train_dataset.type_vocab,
        **common_loader_args,
    )

    labels = train_dataset.label_names[: data_config["num_labels"]]
    model_config = config["model"]
    use_glove_init = model_config.get("use_glove_init", True)
    pretrained_embeddings_path = args.pretrained_embeddings or model_config.get("pretrained_embeddings")
    glove_vocab_path = args.glove_vocab or model_config.get("glove_vocab")
    freeze_embeddings = args.freeze_embeddings or model_config.get("freeze_embeddings", False)
    pretrained_embeddings = None
    if use_glove_init and pretrained_embeddings_path:
        pretrained_embeddings = load_glove_embeddings(
            pretrained_embeddings_path,
            train_dataset.mutation_names,
            model_config["d_model"],
            glove_vocab_path,
        )

    module = MuseAMRModule(
        model_version=model_version,
        mutation_names=train_dataset.mutation_names,
        type_vocab_size=len(train_dataset.type_vocab),
        num_labels=data_config["num_labels"],
        d_model=model_config["d_model"],
        num_heads=model_config.get("num_heads", 4),
        dropout=model_config.get("dropout", 0.1),
        cnn_layers=model_config.get("cnn_layers", 2),
        cnn_stride=model_config.get("cnn_stride", 1),
        spotlight_top_k=model_config.get("spotlight_top_k", 32),
        use_spotlight=model_config.get("use_spotlight", True),
        use_pos_embedding=model_config.get("use_pos_embedding", True),
        asl_gamma_pos=model_config.get("asl_gamma_pos", 0.0),
        asl_gamma_neg=model_config.get("asl_gamma_neg", 4.0),
        asl_margin=model_config.get("asl_margin", 0.05),
        init_bias=model_config.get("init_bias"),
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"].get("weight_decay", 0.0),
        lr_scheduler=model_config.get(
            "lr_scheduler",
            config["training"].get("lr_scheduler", "reduce_on_plateau"),
        ),
        warmup_steps=model_config.get("warmup_steps", config["training"].get("warmup_steps", 0)),
        cosine_t_max=model_config.get("cosine_t_max"),
        one_cycle_max_lr=model_config.get("one_cycle_max_lr"),
        one_cycle_pct_start=model_config.get("one_cycle_pct_start", 0.3),
        one_cycle_div_factor=model_config.get("one_cycle_div_factor", 25.0),
        one_cycle_final_div_factor=model_config.get("one_cycle_final_div_factor", 1e4),
        one_cycle_three_phase=model_config.get("one_cycle_three_phase", False),
        lr_scheduler_monitor=model_config.get("lr_scheduler_monitor", "val/loss"),
        lr_scheduler_mode=model_config.get("lr_scheduler_mode", "min"),
        reduce_on_plateau_factor=model_config.get("reduce_on_plateau_factor", 0.5),
        reduce_on_plateau_patience=model_config.get("reduce_on_plateau_patience", 5),
        pretrained_embeddings=pretrained_embeddings,
        freeze_embeddings=freeze_embeddings,
        pe_dim=model_config.get("pe_dim"),
        output_dir=config["logging"]["output_dir"],
    )
    output_dir = Path(config["logging"]["output_dir"]) / model_version / f"fold_{args.fold}"
    loggers = build_loggers(config, output_dir)
    checkpoint, callbacks = build_callbacks(config, output_dir, enable_lr_monitor=loggers is not False)
    accelerator = "cpu" if args.device == "cpu" else config.get("device", {}).get("accelerator", "auto")
    if args.device == "gpu":
        accelerator = "gpu"
    trainer = pl.Trainer(
        max_epochs=config["training"]["num_epochs"],
        accelerator=accelerator,
        devices=config.get("device", {}).get("devices", "auto"),
        precision=config.get("device", {}).get("precision", "32-true"),
        strategy=config.get("device", {}).get("strategy", "auto"),
        callbacks=callbacks,
        logger=loggers,
        fast_dev_run=args.fast_dev_run or config["training"].get("fast_dev_run", False),
        deterministic=True,
        gradient_clip_val=config["training"].get("gradient_clip_val", 0.0),
        accumulate_grad_batches=config["training"].get("accumulate_grad_batches", 1),
        log_every_n_steps=config.get("logging", {}).get("log_every_n_steps", 50),
        enable_progress_bar=config.get("logging", {}).get("enable_progress_bar", True),
    )
    trainer.fit(module, train_loader, val_loader)
    trainer.test(module, test_loader, ckpt_path="best" if checkpoint.best_model_path else None)

    if checkpoint.best_model_path and not args.fast_dev_run:
        save_artifact(
            output_dir / "artifact",
            checkpoint.best_model_path,
            config,
            train_dataset.mutation_vocab,
            train_dataset.type_vocab,
            labels,
            {
                "model_name": "MuseAMR(PE)" if model_version == "museamr_pe" else "MuseAMR",
                "model_version": model_version,
                "fold": args.fold,
                "seed": int(config.get("seed", 42)) + args.fold,
                "model_hyperparameters": model_config,
            },
        )
        (output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
