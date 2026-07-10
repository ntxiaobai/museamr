from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import load_museamr_checkpoint
from museamr.data import create_dataloader
from museamr.evaluation import evaluate_batches
from museamr.finetuning import freeze_backbone


def main() -> None:
    parser = argparse.ArgumentParser(description="Few-shot fine-tuning with frozen MuseAMR backbone.")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--data", default="examples/data.jsonl")
    parser.add_argument("--metadata", default="examples/metadata.json")
    parser.add_argument("--splits", default="examples/splits.json")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1)
    args = parser.parse_args()
    module = load_museamr_checkpoint(args.artifact)
    freeze_backbone(module, train_label_head=True)
    mutation_vocab = json.loads((Path(args.artifact) / "mutation_vocab.json").read_text(encoding="utf-8"))
    type_vocab = json.loads((Path(args.artifact) / "type_vocab.json").read_text(encoding="utf-8"))
    train_loader, _dataset = create_dataloader(
        args.data,
        args.metadata,
        args.splits,
        fold=args.fold,
        split="train",
        batch_size=2,
        shuffle=True,
        mutation_vocab=mutation_vocab,
        type_vocab=type_vocab,
    )
    optimizer = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad], lr=1e-4)
    module.train()
    for step, batch in enumerate(train_loader):
        if step >= args.max_steps:
            break
        optimizer.zero_grad()
        output = module(batch["flat_table_tokens"], labels=batch["labels"])
        output["loss"].backward()
        optimizer.step()
    test_loader, _dataset = create_dataloader(
        args.data,
        args.metadata,
        args.splits,
        fold=args.fold,
        split="test",
        batch_size=8,
        mutation_vocab=mutation_vocab,
        type_vocab=type_vocab,
    )
    print(
        json.dumps(
            {"mode": "label_region_finetune", "metrics": evaluate_batches(module, test_loader)},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
