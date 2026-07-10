from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from .module import MuseAMRModule
from .model import MUSEAMR_EMBEDDING_DIM
from .model_pe import MUSEAMR_PE_EMBEDDING_DIM


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_artifact(
    artifact_dir: str | Path,
    checkpoint_path: str | Path,
    config: dict[str, Any],
    mutation_vocab: dict[str, int],
    type_vocab: dict[str, int],
    labels: list[str],
    manifest: dict[str, Any],
) -> None:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(checkpoint_path)
    target_ckpt = artifact_dir / "model.ckpt"
    target_ckpt.write_bytes(checkpoint_path.read_bytes())
    (artifact_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_format_version": 1,
                **manifest,
                "checkpoint_file": "model.ckpt",
                "checkpoint_sha256": sha256_file(target_ckpt),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "mutation_vocab.json").write_text(
        json.dumps(mutation_vocab, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (artifact_dir / "type_vocab.json").write_text(
        json.dumps(type_vocab, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (artifact_dir / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    (artifact_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    sums = []
    for name in ["model.ckpt", "manifest.json", "mutation_vocab.json", "type_vocab.json", "labels.json", "config.yaml"]:
        sums.append(f"{sha256_file(artifact_dir / name)}  {name}")
    (artifact_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def load_museamr_checkpoint(artifact_dir: str | Path, map_location: str | torch.device = "cpu") -> MuseAMRModule:
    artifact_dir = Path(artifact_dir)
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))
    checkpoint = artifact_dir / manifest.get("checkpoint_file", "model.ckpt")
    actual_sha = sha256_file(checkpoint)
    expected_sha = manifest.get("checkpoint_sha256")
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"Checkpoint SHA256 mismatch for {checkpoint}.")
    config = yaml.safe_load((artifact_dir / "config.yaml").read_text(encoding="utf-8"))
    mutation_vocab = json.loads((artifact_dir / "mutation_vocab.json").read_text(encoding="utf-8"))
    type_vocab = json.loads((artifact_dir / "type_vocab.json").read_text(encoding="utf-8"))
    labels = json.loads((artifact_dir / "labels.json").read_text(encoding="utf-8"))
    mutation_names = [name for name, _idx in sorted(mutation_vocab.items(), key=lambda item: item[1])]
    model_config = config.get("model", {})
    default_dim = (
        MUSEAMR_PE_EMBEDDING_DIM
        if manifest["model_version"] == "museamr_pe"
        else MUSEAMR_EMBEDDING_DIM
    )
    module = MuseAMRModule(
        model_version=manifest["model_version"],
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
        pe_dim=model_config.get("pe_dim"),
    )
    state = torch.load(checkpoint, map_location=map_location)
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    module.load_state_dict(state_dict, strict=True)
    module.eval()
    return module
