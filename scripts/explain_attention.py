from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import load_museamr_checkpoint
from museamr.data import create_dataloader
from museamr.interpret import explain_attention


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small attention explanation batch.")
    parser.add_argument("--artifact", required=True)
    args = parser.parse_args()
    module = load_museamr_checkpoint(args.artifact)
    mutation_vocab = json.loads((Path(args.artifact) / "mutation_vocab.json").read_text(encoding="utf-8"))
    type_vocab = json.loads((Path(args.artifact) / "type_vocab.json").read_text(encoding="utf-8"))
    loader, _dataset = create_dataloader(
        "examples/data.jsonl",
        "examples/metadata.json",
        "examples/splits.json",
        fold=0,
        split="test",
        batch_size=1,
        mutation_vocab=mutation_vocab,
        type_vocab=type_vocab,
    )
    output = explain_attention(module, next(iter(loader)))
    print(output["interpretation"].keys())


if __name__ == "__main__":
    main()
