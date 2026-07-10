from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader, Dataset


SNP_PATTERN = re.compile(r"^(.*)_([a-zA-Z])(-?\d+)([a-zA-Z!])$")
INDEL_PATTERN = re.compile(r"^(.*)_(-?\d+)_(n?fs(?:ins|del))$")


@dataclass(frozen=True)
class MutationToken:
    name: str
    k: int
    type: str


def parse_mutation_feature(feature: str) -> Optional[MutationToken]:
    snp = SNP_PATTERN.match(feature)
    if snp:
        name, ref, pos, mut = snp.groups()
        return MutationToken(name=name, k=int(pos), type=ref + mut)
    indel = INDEL_PATTERN.match(feature)
    if indel:
        name, pos, _indel_type = indel.groups()
        return MutationToken(name=name, k=int(pos), type="indel")
    return None


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build_vocabs(samples: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
    names = set()
    types = set()
    for sample in samples:
        for feature in sample.get("mutation_feature", []) or []:
            token = parse_mutation_feature(feature)
            if token is not None:
                names.add(token.name)
                types.add(token.type)
    mutation_vocab = {"<PAD>": 0, "<UNK>": 1}
    mutation_vocab.update({name: i + 2 for i, name in enumerate(sorted(names))})
    type_vocab = {"<PAD>": 0, "<UNK>": 1}
    type_vocab.update({name: i + 2 for i, name in enumerate(sorted(types))})
    return mutation_vocab, type_vocab


class MuseAMRDataset(Dataset):
    def __init__(
        self,
        data_path: str | Path,
        metadata_path: str | Path,
        splits_path: str | Path,
        fold: int = 0,
        split: str = "train",
        num_labels: Optional[int] = None,
        mutation_vocab: Optional[dict[str, int]] = None,
        type_vocab: Optional[dict[str, int]] = None,
    ):
        self.data_path = Path(data_path)
        self.metadata_path = Path(metadata_path)
        self.splits_path = Path(splits_path)
        self.fold = fold
        self.split = split
        self.metadata = load_json(metadata_path)
        self.label_names = self.metadata.get("label_names", [])
        self.num_labels = num_labels or len(self.label_names)
        all_samples = {row["sample_id"]: row for row in load_jsonl(data_path)}
        self.mutation_vocab, self.type_vocab = (
            (mutation_vocab, type_vocab) if mutation_vocab is not None and type_vocab is not None else build_vocabs(list(all_samples.values()))
        )
        split_ids = self._split_ids(load_json(splits_path), fold, split)
        self.samples = []
        for sample_id in split_ids:
            sample = all_samples.get(sample_id)
            if sample is None:
                continue
            labels = sample.get("labels", [])[: self.num_labels]
            if labels and any(not _is_missing_label(value) for value in labels):
                self.samples.append(sample)

    def _split_ids(self, splits: dict[str, Any], fold: int, split: str) -> list[str]:
        fold_key = f"fold_{fold}"
        if fold_key in splits:
            return splits[fold_key][split]
        ids = set()
        for label_splits in splits.values():
            if isinstance(label_splits, dict) and fold_key in label_splits:
                ids.update(label_splits[fold_key][split])
        return sorted(ids)

    @property
    def mutation_names(self) -> list[str]:
        return [name for name, _idx in sorted(self.mutation_vocab.items(), key=lambda item: item[1])]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        labels = [
            float(value) if not _is_missing_label(value) else float("nan")
            for value in sample.get("labels", [])[: self.num_labels]
        ]
        return {
            "sample_id": sample["sample_id"],
            "flat_table_tokens": self._process_tokens(sample),
            "label": torch.tensor(labels, dtype=torch.float32),
        }

    def _process_tokens(self, sample: dict[str, Any]) -> dict[str, Any]:
        tokens = []
        raw_features = []
        for feature in sample.get("mutation_feature", []) or []:
            parsed = parse_mutation_feature(feature)
            if parsed is None:
                continue
            tokens.append(
                {
                    "type_id": self.type_vocab.get(parsed.type, self.type_vocab["<UNK>"]),
                    "k_pos": parsed.k,
                    "val": 1.0,
                    "name_id": self.mutation_vocab.get(parsed.name, self.mutation_vocab["<UNK>"]),
                }
            )
            raw_features.append(feature)
        order = sorted(range(len(tokens)), key=lambda i: (tokens[i]["name_id"], tokens[i]["k_pos"]))
        return {
            "type_ids": [tokens[i]["type_id"] for i in order],
            "k_pos": [tokens[i]["k_pos"] for i in order],
            "vals": [tokens[i]["val"] for i in order],
            "name_ids": [tokens[i]["name_id"] for i in order],
            "raw_features": [raw_features[i] for i in order],
        }


def museamr_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_len = max(1, max(len(item["flat_table_tokens"]["type_ids"]) for item in batch))
    batch_size = len(batch)
    padded_type_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    padded_k_pos = torch.zeros((batch_size, max_len), dtype=torch.long)
    padded_vals = torch.zeros((batch_size, max_len), dtype=torch.float32)
    padded_name_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
    padded_mask = torch.ones((batch_size, max_len), dtype=torch.bool)
    raw_features = []
    for i, item in enumerate(batch):
        tokens = item["flat_table_tokens"]
        length = len(tokens["type_ids"])
        raw_features.append(tokens.get("raw_features", []))
        if length == 0:
            continue
        padded_type_ids[i, :length] = torch.tensor(tokens["type_ids"], dtype=torch.long)
        padded_k_pos[i, :length] = torch.tensor(tokens["k_pos"], dtype=torch.long)
        padded_vals[i, :length] = torch.tensor(tokens["vals"], dtype=torch.float32)
        padded_name_ids[i, :length] = torch.tensor(tokens["name_ids"], dtype=torch.long)
        padded_mask[i, :length] = False
    return {
        "sample_ids": [item["sample_id"] for item in batch],
        "flat_table_tokens": {
            "type_ids": padded_type_ids,
            "k_pos": padded_k_pos,
            "val": padded_vals,
            "name_ids": padded_name_ids,
            "token_padding_mask": padded_mask,
            "raw_features": raw_features,
        },
        "labels": torch.stack([item["label"] for item in batch]),
    }


def create_dataloader(
    data_path: str | Path,
    metadata_path: str | Path,
    splits_path: str | Path,
    fold: int,
    split: str,
    batch_size: int,
    num_workers: int = 0,
    shuffle: bool = False,
    pin_memory: bool = False,
    num_labels: Optional[int] = None,
    mutation_vocab: Optional[dict[str, int]] = None,
    type_vocab: Optional[dict[str, int]] = None,
) -> tuple[DataLoader, MuseAMRDataset]:
    dataset = MuseAMRDataset(
        data_path=data_path,
        metadata_path=metadata_path,
        splits_path=splits_path,
        fold=fold,
        split=split,
        num_labels=num_labels,
        mutation_vocab=mutation_vocab,
        type_vocab=type_vocab,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=museamr_collate_fn,
    )
    return loader, dataset


def _is_missing_label(value: Any) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).lower() == "nan"
