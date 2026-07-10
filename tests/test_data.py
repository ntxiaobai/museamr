from __future__ import annotations

import json

import numpy as np
import pytest

from museamr.data import MuseAMRDataset, build_vocabs, museamr_collate_fn, parse_mutation_feature
from museamr.pe_data import MuseAMRPEData


def test_parse_mutation_feature_handles_snp_indel_and_negative_position():
    assert parse_mutation_feature("rpoB_S450L").name == "rpoB"
    assert parse_mutation_feature("fabG1_c-15t").k == -15
    assert parse_mutation_feature("rpoB_450_fsins").type == "indel"
    assert parse_mutation_feature("not-a-mutation") is None


def test_vocab_is_deterministic_with_special_tokens():
    samples = [{"mutation_feature": ["rpoB_S450L", "katG_S315T", "rpoB_450_fsins"]}]
    mutation_vocab, type_vocab = build_vocabs(samples)
    assert mutation_vocab["<PAD>"] == 0
    assert mutation_vocab["<UNK>"] == 1
    assert type_vocab["<PAD>"] == 0
    assert type_vocab["<UNK>"] == 1
    assert list(mutation_vocab) == ["<PAD>", "<UNK>", "katG", "rpoB"]


def test_dataset_and_collate_example():
    dataset = MuseAMRDataset("examples/data.jsonl", "examples/metadata.json", "examples/splits.json", split="train")
    batch = museamr_collate_fn([dataset[0], dataset[1]])
    assert batch["flat_table_tokens"]["type_ids"].shape[0] == 2
    assert batch["labels"].shape == (2, 3)


def test_pe_embeddings_use_each_samples_slot_order(tmp_path):
    h5py = pytest.importorskip("h5py")
    rows = [
        {
            "sample_id": "sample-a",
            "mutation_feature": ["katG_S315T", "rpoB_S450L"],
            "labels": [1],
        },
        {
            "sample_id": "sample-b",
            "mutation_feature": ["katG_S315T", "rpoB_S450L"],
            "labels": [0],
        },
    ]
    data_path = tmp_path / "data.jsonl"
    data_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"label_names": ["INH"]}), encoding="utf-8")
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"fold_0": {"train": ["sample-a", "sample-b"], "val": [], "test": []}}),
        encoding="utf-8",
    )
    pe_path = tmp_path / "pe.h5"
    with h5py.File(pe_path, "w") as h5f:
        samples = h5f.create_group("samples")
        for sample_id, slots, values in [
            ("sample-a", ["katG", "rpoB"], [[1.0], [2.0]]),
            ("sample-b", ["rpoB", "katG"], [[20.0], [10.0]]),
        ]:
            group = samples.create_group(sample_id)
            group.create_dataset("embeddings", data=np.asarray(values, dtype=np.float32))
            group.create_dataset("slot_ids", data=np.asarray(slots, dtype=h5py.string_dtype("utf-8")))

    dataset = MuseAMRPEData(
        data_path=data_path,
        metadata_path=metadata_path,
        splits_path=splits_path,
        split="train",
        pe_path=pe_path,
    )
    assert [float(value[0]) for value in dataset[0]["flat_table_tokens"]["esmc_embeddings"]] == [
        1.0,
        2.0,
    ]
    assert [float(value[0]) for value in dataset[1]["flat_table_tokens"]["esmc_embeddings"]] == [
        10.0,
        20.0,
    ]
    dataset.close()
