from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


class ESMCEncoder(torch.nn.Module):
    """Small public ESMC wrapper used only by the PE precompute extra."""

    def __init__(self, model_name: str = "esmc_300m", device: str = "cuda", max_batch_size: int = 8):
        super().__init__()
        try:
            from esm.models.esmc import ESMC
            from esm.sdk.api import ESMProtein
        except ImportError as exc:
            raise ImportError(
                "PE precomputation requires the optional ESM dependency. "
                "Install with `pip install -e '.[pe-precompute]'`."
            ) from exc
        self.esm_protein_cls = ESMProtein
        self.model_name = model_name
        self.max_batch_size = max_batch_size
        self.esmc = ESMC.from_pretrained(model_name).to(device)
        self.esmc.eval()
        for parameter in self.esmc.parameters():
            parameter.requires_grad = False

    def forward(self, sequences: list[str]) -> torch.Tensor:
        all_embeddings = []
        pad_id = self.esmc.tokenizer.pad_token_id
        with torch.no_grad():
            for start in range(0, len(sequences), self.max_batch_size):
                batch_sequences = sequences[start : start + self.max_batch_size]
                proteins = [self.esm_protein_cls(sequence=seq) for seq in batch_sequences]
                token_tensors = []
                current_device = next(self.esmc.parameters()).device
                for protein in proteins:
                    protein_tensor = self.esmc.encode(protein)
                    if protein_tensor.sequence is None:
                        raise ValueError("ESMC encoding returned an empty sequence tensor.")
                    seq_tokens = protein_tensor.sequence
                    if seq_tokens.dim() == 2:
                        seq_tokens = seq_tokens.squeeze(0)
                    token_tensors.append(seq_tokens.to(current_device))
                if not token_tensors:
                    continue

                max_len = max(tokens.size(0) for tokens in token_tensors)
                padded = torch.full(
                    (len(token_tensors), max_len),
                    pad_id,
                    device=current_device,
                    dtype=token_tensors[0].dtype,
                )
                for i, tokens in enumerate(token_tensors):
                    padded[i, : tokens.size(0)] = tokens
                attention_mask = padded != pad_id
                output = self.esmc(sequence_tokens=padded, sequence_id=attention_mask)
                mask = attention_mask.unsqueeze(-1).to(output.embeddings.dtype)
                pooled = (output.embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                all_embeddings.append(pooled)
        if not all_embeddings:
            raise ValueError("No ESMC embeddings were produced.")
        return torch.cat(all_embeddings, dim=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute MuseAMR(PE) ESMC embeddings.")
    parser.add_argument("--config", default=None, help="Optional YAML config containing data/model settings.")
    parser.add_argument("--data", default=None, help="JSONL data path. Overrides config data.data_path.")
    parser.add_argument("--output-file", default=None, help="Output HDF5 file.")
    parser.add_argument("--model-name", default=None, help="ESMC model name, e.g. esmc_300m.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Number of protein sequences per encode batch.",
    )
    parser.add_argument("--encoder-batch-size", type=int, default=8, help="ESMC internal max batch size.")
    parser.add_argument("--max-sequence-length", type=int, default=1024)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Optional[str]) -> dict:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def iter_samples(data_path: Path, max_sequence_length: int):
    with data_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            sequences = []
            slot_ids = []
            for seq in sample.get("sequences", []) or []:
                sequence = seq.get("sequence", "")
                if len(sequence) > max_sequence_length:
                    sequence = sequence[:max_sequence_length]
                if not sequence:
                    continue
                sequences.append(sequence)
                slot_ids.append(seq.get("slot_id") or seq.get("gene") or "")
            yield sample["sample_id"], sequences, slot_ids


def create_sample_buffer(count: int, embedding_dim: int) -> torch.Tensor:
    return torch.zeros((count, embedding_dim), dtype=torch.float32)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    precompute_cfg = data_cfg.get("precomputed_embeddings", {})

    data_path = Path(args.data or data_cfg.get("data_path", "examples/data.jsonl"))
    output_file = Path(
        args.output_file or precompute_cfg.get("file", "precomputed_embeddings/pe_embeddings.h5")
    )
    model_name = args.model_name or model_cfg.get("esmc_model_name", "esmc_300m")
    max_len = int(args.max_sequence_length or data_cfg.get("max_sequence_length", 1024))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists() and not args.overwrite:
        raise FileExistsError(f"{output_file} exists; pass --overwrite to replace it.")

    encoder = ESMCEncoder(
        model_name=model_name,
        device=device,
        max_batch_size=args.encoder_batch_size,
    )

    sample_lengths: dict[str, int] = {}
    slot_mapping: dict[str, list[str]] = {}
    remaining_sequences: dict[str, int] = {}
    sample_buffers: dict[str, Optional[torch.Tensor]] = {}
    pending_sequences: list[str] = []
    pending_meta: list[tuple[str, int]] = []
    embedding_dim: Optional[int] = None
    total_samples = 0
    total_sequences = 0
    total_written_samples: list[str] = []

    def flush_batch() -> None:
        nonlocal embedding_dim
        if not pending_sequences:
            return
        with torch.no_grad():
            batch_embeddings = encoder(pending_sequences)
        batch_embeddings = batch_embeddings.detach().cpu()
        if embedding_dim is None:
            embedding_dim = int(batch_embeddings.shape[-1])
        for emb, (sample_id, seq_idx) in zip(batch_embeddings, pending_meta):
            if sample_buffers[sample_id] is None:
                sample_buffers[sample_id] = create_sample_buffer(sample_lengths[sample_id], embedding_dim)
            sample_buffers[sample_id][seq_idx] = emb
            remaining_sequences[sample_id] -= 1
        pending_sequences.clear()
        pending_meta.clear()

    def write_completed_samples(h5_samples_group) -> None:
        completed = [sid for sid, remaining in remaining_sequences.items() if remaining == 0]
        for sample_id in completed:
            data = sample_buffers.pop(sample_id)
            if data is None:
                continue
            grp = h5_samples_group.create_group(sample_id)
            grp.create_dataset("embeddings", data=data.numpy(), compression="gzip")
            str_dtype = h5py.string_dtype(encoding="utf-8")
            grp.create_dataset(
                "slot_ids",
                data=np.array(slot_mapping[sample_id], dtype=str_dtype),
                dtype=str_dtype,
            )
            del sample_lengths[sample_id]
            del remaining_sequences[sample_id]
            del slot_mapping[sample_id]
            total_written_samples.append(sample_id)

    with h5py.File(output_file, "w") as h5f:
        samples_group = h5f.create_group("samples")
        iterator = iter_samples(data_path, max_len)
        for sample_id, sequences, slot_ids in tqdm(iterator, desc="Precomputing PE", unit="sample"):
            if not sequences:
                continue
            total_samples += 1
            total_sequences += len(sequences)
            sample_lengths[sample_id] = len(sequences)
            slot_mapping[sample_id] = [slot if slot is not None else "" for slot in slot_ids]
            remaining_sequences[sample_id] = len(sequences)
            sample_buffers[sample_id] = None
            for idx, seq in enumerate(sequences):
                pending_sequences.append(seq)
                pending_meta.append((sample_id, idx))
                if len(pending_sequences) >= args.batch_size:
                    flush_batch()
                    write_completed_samples(samples_group)

        flush_batch()
        write_completed_samples(samples_group)
        if remaining_sequences:
            missing = ", ".join(list(remaining_sequences.keys())[:5])
            raise RuntimeError(f"{len(remaining_sequences)} samples were not written, e.g. {missing}")
        if embedding_dim is None:
            raise RuntimeError("No valid protein sequences were found.")

        h5f.attrs["esmc_model_name"] = model_name
        h5f.attrs["embedding_dim"] = int(embedding_dim)
        h5f.attrs["max_sequence_length"] = int(max_len)
        h5f.attrs["total_samples"] = int(len(total_written_samples))
        h5f.attrs["total_sequences"] = int(total_sequences)

    manifest = {
        "embedding_file": str(output_file),
        "esmc_model_name": model_name,
        "embedding_dim": int(embedding_dim),
        "max_sequence_length": int(max_len),
        "total_samples": len(total_written_samples),
        "total_sequences": total_sequences,
    }
    manifest_path = output_file.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Precomputed {total_sequences} sequences for {len(total_written_samples)} / {total_samples} "
        f"samples into {output_file}"
    )


if __name__ == "__main__":
    main()
