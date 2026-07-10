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


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrated Gradients entry point placeholder.")
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--target-label", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    try:
        from captum.attr import IntegratedGradients
    except ImportError as exc:
        raise SystemExit("IG requires the optional interpret extra: pip install -e '.[interpret]'") from exc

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
    batch = next(iter(loader))
    flat = batch["flat_table_tokens"]
    h = module.model._base_embedding(flat).detach()
    baseline = torch.zeros_like(h)

    def forward_from_h(embedded):
        return module.model.forward_from_embeddings(embedded, flat)["logits"][:, args.target_label]

    ig = IntegratedGradients(forward_from_h)
    attributions, delta = ig.attribute(h, baselines=baseline, return_convergence_delta=True)
    token_scores = attributions.sum(dim=-1).squeeze(0).detach().cpu().tolist()
    raw_features = flat.get("raw_features", [[]])[0]
    result = {
        "target_label": args.target_label,
        "baseline": "zero_initial_embedding",
        "convergence_delta": [float(x) for x in delta.detach().cpu().reshape(-1).tolist()],
        "attributions": [
            {"feature": raw_features[i] if i < len(raw_features) else None, "score": float(score)}
            for i, score in enumerate(token_scores)
            if not bool(flat["token_padding_mask"][0, i])
        ],
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
