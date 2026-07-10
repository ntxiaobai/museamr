from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import MuseAMRDataset, museamr_collate_fn, parse_mutation_feature


class MuseAMRPEData(MuseAMRDataset):
    def __init__(
        self,
        *args,
        pe_path: str | Path,
        pe_dim: Optional[int] = None,
        missing_strategy: str = "zeros",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if missing_strategy != "zeros":
            raise ValueError("Only missing_strategy='zeros' is currently supported.")
        self.pe_path = Path(pe_path)
        self.pe_dim = pe_dim
        self.missing_strategy = missing_strategy
        self._h5 = None

    def _open(self):
        if self._h5 is None:
            try:
                import h5py
            except ImportError as exc:
                raise ImportError("MuseAMR(PE) data loading requires the optional 'pe' extra.") from exc
            self._h5 = h5py.File(self.pe_path, "r")
        return self._h5

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        sample = self.samples[idx]
        item["flat_table_tokens"]["esmc_embeddings"] = self._sample_embeddings(sample)
        return item

    def _sample_embeddings(self, sample: dict[str, Any]) -> list[np.ndarray]:
        h5 = self._open()
        sample_id = sample["sample_id"]
        if sample_id not in h5["samples"]:
            dim = self._embedding_dim()
            return [np.zeros(dim, dtype=np.float32) for _ in item_features(sample)]
        sample_group = h5["samples"][sample_id]
        sample_embeddings = sample_group["embeddings"][:]
        slot_ids = sample_group["slot_ids"][:]
        decoded_slots = [
            slot.decode("utf-8") if isinstance(slot, bytes) else str(slot) for slot in slot_ids
        ]
        slot_map = {slot: i for i, slot in enumerate(decoded_slots)}
        dim = sample_embeddings.shape[1]
        if self.pe_dim is not None and dim != self.pe_dim:
            raise ValueError(f"Expected PE dim {self.pe_dim}, got {dim}.")
        result = []
        for feature in item_features(sample):
            parsed = parse_mutation_feature(feature)
            slot_idx = slot_map.get(parsed.name) if parsed is not None else None
            if slot_idx is None or slot_idx >= sample_embeddings.shape[0]:
                result.append(np.zeros(dim, dtype=np.float32))
            else:
                result.append(sample_embeddings[slot_idx].astype(np.float32))
        return result

    def _embedding_dim(self) -> int:
        if self.pe_dim is not None:
            return self.pe_dim
        h5 = self._open()
        first_sample = next(iter(h5["samples"].keys()))
        self.pe_dim = int(h5["samples"][first_sample]["embeddings"].shape[1])
        return self.pe_dim

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


def museamr_pe_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    collated = museamr_collate_fn(batch)
    max_len = collated["flat_table_tokens"]["type_ids"].shape[1]
    batch_size = len(batch)
    emb_dim = 0
    for item in batch:
        embs = item["flat_table_tokens"].get("esmc_embeddings", [])
        if embs:
            emb_dim = int(embs[0].shape[0])
            break
    if emb_dim == 0:
        raise ValueError("PE batch does not contain any embedding dimension information.")
    padded = torch.zeros((batch_size, max_len, emb_dim), dtype=torch.float32)
    for i, item in enumerate(batch):
        embs = item["flat_table_tokens"].get("esmc_embeddings", [])
        if embs:
            padded[i, : len(embs)] = torch.tensor(np.stack(embs), dtype=torch.float32)
    collated["flat_table_tokens"]["esmc_embeddings"] = padded
    return collated


def create_pe_dataloader(
    data_path,
    metadata_path,
    splits_path,
    pe_path,
    fold: int,
    split: str,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = False,
    pin_memory: bool = False,
    num_labels: Optional[int] = None,
    mutation_vocab: Optional[dict[str, int]] = None,
    type_vocab: Optional[dict[str, int]] = None,
):
    dataset = MuseAMRPEData(
        data_path=data_path,
        metadata_path=metadata_path,
        splits_path=splits_path,
        fold=fold,
        split=split,
        num_labels=num_labels,
        mutation_vocab=mutation_vocab,
        type_vocab=type_vocab,
        pe_path=pe_path,
    )
    return (
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=museamr_pe_collate_fn,
        ),
        dataset,
    )


def item_features(sample: dict[str, Any]) -> list[str]:
    parsed_features = []
    for feature in sample.get("mutation_feature", []) or []:
        if parse_mutation_feature(feature) is not None:
            parsed_features.append(feature)
    parsed_features.sort(key=lambda feat: (parse_mutation_feature(feat).name, parse_mutation_feature(feat).k))
    return parsed_features
