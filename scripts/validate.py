from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import load_museamr_checkpoint
from museamr.data import create_dataloader
from museamr.evaluation import evaluate_batches


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a MuseAMR artifact.")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--data", default="examples/data.jsonl")
    parser.add_argument("--metadata", default="examples/metadata.json")
    parser.add_argument("--splits", default="examples/splits.json")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    module = load_museamr_checkpoint(args.artifact)
    vocab = json.loads((Path(args.artifact) / "mutation_vocab.json").read_text(encoding="utf-8"))
    type_vocab = json.loads((Path(args.artifact) / "type_vocab.json").read_text(encoding="utf-8"))
    loader, _dataset = create_dataloader(
        args.data,
        args.metadata,
        args.splits,
        fold=args.fold,
        split=args.split,
        batch_size=8,
        mutation_vocab=vocab,
        type_vocab=type_vocab,
    )
    print(json.dumps(evaluate_batches(module, loader), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
