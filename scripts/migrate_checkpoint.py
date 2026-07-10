from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import save_artifact
from museamr.model import MUSEAMR_EMBEDDING_DIM
from museamr.model_pe import MUSEAMR_PE_EMBEDDING_DIM
from museamr.module import MuseAMRModule


_LEGACY_ENCODER_RE = re.compile(r"^(model\.encoder\.)resnet_(\d+)(\..+)$")
_NUMERIC_ENCODER_RE = re.compile(r"^(model\.encoder\.)(\d+)(\..+)$")


def normalize_state_dict_keys(
    state_dict: dict[str, torch.Tensor],
    expected_keys: set[str],
) -> tuple[dict[str, torch.Tensor], int]:
    """Normalize equivalent public/legacy encoder block names before strict loading."""
    normalized = {}
    renamed = 0
    for key, value in state_dict.items():
        candidates = [key]
        legacy_match = _LEGACY_ENCODER_RE.match(key)
        if legacy_match:
            candidates.append(f"{legacy_match.group(1)}{legacy_match.group(2)}{legacy_match.group(3)}")
        numeric_match = _NUMERIC_ENCODER_RE.match(key)
        if numeric_match:
            candidates.append(
                f"{numeric_match.group(1)}resnet_{numeric_match.group(2)}{numeric_match.group(3)}"
            )

        new_key = next((candidate for candidate in candidates if candidate in expected_keys), key)
        if new_key in normalized:
            raise ValueError(f"Duplicate checkpoint key after normalization: {new_key}")
        normalized[new_key] = value
        renamed += int(new_key != key)
    return normalized, renamed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package a confirmed MuseAMR/WideMutationModelV3 checkpoint as a public artifact."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--target-version", required=True, choices=["museamr", "museamr_pe"])
    parser.add_argument(
        "--config",
        required=True,
        help="Public MuseAMR YAML config for the migrated artifact.",
    )
    parser.add_argument("--mutation-vocab", required=True, help="JSON mapping mutation names to integer IDs.")
    parser.add_argument("--type-vocab", required=True, help="JSON mapping mutation types to integer IDs.")
    parser.add_argument("--labels", required=True, help="JSON list of label names in model order.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--pe-manifest",
        default=None,
        help="Required metadata companion for museamr_pe artifacts.",
    )
    parser.add_argument("--code-commit", default="unknown")
    parser.add_argument("--data-version", default="unknown")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    mutation_vocab = json.loads(Path(args.mutation_vocab).read_text(encoding="utf-8"))
    type_vocab = json.loads(Path(args.type_vocab).read_text(encoding="utf-8"))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    mutation_names = [name for name, _idx in sorted(mutation_vocab.items(), key=lambda item: item[1])]
    model_config = config.get("model", {})
    default_dim = (
        MUSEAMR_PE_EMBEDDING_DIM
        if args.target_version == "museamr_pe"
        else MUSEAMR_EMBEDDING_DIM
    )

    module = MuseAMRModule(
        model_version=args.target_version,
        mutation_names=mutation_names,
        type_vocab_size=len(type_vocab),
        num_labels=len(labels),
        d_model=model_config.get("d_model", model_config.get("projection_dim", default_dim)),
        num_heads=model_config.get("num_heads", 8),
        dropout=model_config.get("dropout", 0.1),
        cnn_layers=model_config.get("cnn_layers", 4),
        cnn_stride=model_config.get("cnn_stride", 1),
        spotlight_top_k=model_config.get("spotlight_top_k", 32),
        use_spotlight=model_config.get("use_spotlight", True),
        use_pos_embedding=model_config.get("use_pos_embedding", True),
        asl_gamma_pos=model_config.get("asl_gamma_pos", 0.0),
        asl_gamma_neg=model_config.get("asl_gamma_neg", 4.0),
        asl_margin=model_config.get("asl_margin", 0.05),
        init_bias=model_config.get("init_bias"),
        learning_rate=config.get("training", {}).get("learning_rate", 1e-4),
        weight_decay=config.get("training", {}).get("weight_decay", 0.0),
        pe_dim=model_config.get("pe_dim"),
        output_dir=str(Path(args.output_dir)),
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state_dict = (
        checkpoint["state_dict"]
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint
        else checkpoint
    )
    state_dict, renamed_keys = normalize_state_dict_keys(state_dict, set(module.state_dict()))
    module.load_state_dict(state_dict, strict=True)

    temp_ckpt = Path(args.output_dir) / "_validated_model.ckpt"
    temp_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, temp_ckpt)

    manifest = {
        "model_name": "MuseAMR(PE)" if args.target_version == "museamr_pe" else "MuseAMR",
        "model_version": args.target_version,
        "code_commit": args.code_commit,
        "data_version": args.data_version,
        "fold": args.fold,
        "seed": args.seed,
        "model_hyperparameters": model_config,
        "migration": {
            "source_checkpoint": str(Path(args.checkpoint)),
            "strict_load_verified": True,
            "renamed_state_dict_keys": renamed_keys,
        },
    }
    if args.target_version == "museamr_pe":
        if args.pe_manifest is None:
            raise SystemExit("--pe-manifest is required for museamr_pe artifacts.")
        manifest["protein_embedding_manifest"] = Path(args.pe_manifest).name

    save_artifact(
        args.output_dir,
        temp_ckpt,
        config,
        mutation_vocab,
        type_vocab,
        labels,
        manifest,
    )
    temp_ckpt.unlink(missing_ok=True)
    if args.pe_manifest is not None:
        shutil.copy2(args.pe_manifest, Path(args.output_dir) / Path(args.pe_manifest).name)
    print(f"Wrote artifact to {args.output_dir}")


if __name__ == "__main__":
    main()
