from __future__ import annotations

import pytest
import torch

from museamr.data import MuseAMRDataset, museamr_collate_fn
from museamr.finetuning import freeze_backbone
from museamr.model import MUSEAMR_EMBEDDING_DIM, MuseAMR
from museamr.model_pe import MUSEAMR_PE_EMBEDDING_DIM, MuseAMRPE


def _batch():
    dataset = MuseAMRDataset(
        "examples/data.jsonl",
        "examples/metadata.json",
        "examples/splits.json",
        split="train",
    )
    return dataset, museamr_collate_fn([dataset[0], dataset[1]])


def test_paper_embedding_dimensions_are_explicit():
    assert MUSEAMR_EMBEDDING_DIM == 768
    assert MUSEAMR_PE_EMBEDDING_DIM == 960


def test_museamr_forward_and_interpretation():
    dataset, batch = _batch()
    model = MuseAMR(
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        cnn_layers=1,
        num_labels=3,
        spotlight_top_k=2,
    )
    output = model(batch["flat_table_tokens"], batch["labels"], return_interpretation=True)
    assert output["logits"].shape == (2, 3)
    assert output["loss"] is not None
    assert "attn_weights" in output["interpretation"]


def test_museamr_encoder_keys_match_legacy_checkpoint_names():
    dataset, _batch_data = _batch()
    model = MuseAMR(
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        cnn_layers=1,
        num_labels=3,
    )
    assert "encoder.resnet_0.conv1.weight" in model.state_dict()


def test_museamr_accepts_frozen_pretrained_name_embeddings():
    dataset, _batch_data = _batch()
    pretrained = torch.randn(len(dataset.mutation_names), 16)
    model = MuseAMR(
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        cnn_layers=1,
        num_labels=3,
        pretrained_embeddings=pretrained,
        freeze_embeddings=True,
    )
    assert torch.allclose(model.name_embedding.weight, pretrained)
    assert not model.name_embedding.weight.requires_grad


def test_freeze_backbone_keeps_cross_attention_trainable():
    dataset, _batch_data = _batch()
    model = MuseAMR(
        mutation_names=dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        cnn_layers=1,
        num_labels=3,
    )
    freeze_backbone(model)
    assert not model.name_embedding.weight.requires_grad
    assert not next(model.encoder.parameters()).requires_grad
    assert model.label_embeddings.requires_grad
    assert next(model.cross_attention.parameters()).requires_grad
    assert next(model.layer_norm_labels.parameters()).requires_grad
    assert next(model.classifier.parameters()).requires_grad


def test_museamr_rejects_pe_inputs_and_pe_requires_them():
    dataset, batch = _batch()
    model = MuseAMR(
        dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        num_labels=3,
    )
    batch["flat_table_tokens"]["esmc_embeddings"] = torch.zeros(
        2,
        batch["flat_table_tokens"]["type_ids"].shape[1],
        16,
    )
    with pytest.raises(ValueError, match="does not accept"):
        model(batch["flat_table_tokens"])
    pe_model = MuseAMRPE(
        dataset.mutation_names,
        type_vocab_size=len(dataset.type_vocab),
        d_model=16,
        num_heads=4,
        num_labels=3,
    )
    del batch["flat_table_tokens"]["esmc_embeddings"]
    with pytest.raises(ValueError, match="requires"):
        pe_model(batch["flat_table_tokens"])
