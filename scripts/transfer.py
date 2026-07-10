from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from museamr.artifacts import load_museamr_checkpoint
from museamr.data import museamr_collate_fn, parse_mutation_feature
from museamr.finetuning import FreezeStrategy
from museamr.metrics import roc_upper_left_threshold
from museamr.model import MuseAMR
from museamr.model_pe import MuseAMRPE


TARGET_DRUGS = ["BDQ", "DLM", "LZD"]


class TransferDataset(Dataset):
    """External transfer dataset with public MuseAMR tokenization."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        label_names: list[str],
        target_label_names: list[str],
        mutation_vocab: dict[str, int],
        type_vocab: dict[str, int],
    ):
        self.rows = rows
        self.label_names = label_names
        self.target_label_names = target_label_names
        self.mutation_vocab = mutation_vocab
        self.type_vocab = type_vocab
        self.label_indices = [label_names.index(name) for name in target_label_names]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.rows[idx]
        labels = []
        raw_labels = sample.get("labels", [])
        for label_idx in self.label_indices:
            value = raw_labels[label_idx] if label_idx < len(raw_labels) else None
            labels.append(float(value) if not is_missing(value) else float("nan"))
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


class NewDrugHead(nn.Module):
    """Drug-specific projection head used by the embedding-transfer mode."""

    def __init__(self, d_model: int, hidden_dim: int = 128):
        super().__init__()
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Linear(d_model, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
        else:
            self.net = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ModelWithNewHead(nn.Module):
    """Wrap a MuseAMR model and replace the transferred drug logit with a new head."""

    def __init__(self, base_model: nn.Module, new_head: NewDrugHead, new_drug_idx: int):
        super().__init__()
        self.base = base_model
        self.new_head = new_head
        self.new_drug_idx = new_drug_idx
        self._label_features = None
        self._hook = self.base.layer_norm_labels.register_forward_hook(self._capture)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    def _capture(self, _module, _inp, out):
        self._label_features = out

    def forward(self, **kwargs):
        output = self.base(**kwargs)
        feat = self._label_features[:, self.new_drug_idx, :]
        logits = output["logits"].clone()
        logits[:, self.new_drug_idx] = self.new_head(feat)
        output["logits"] = logits
        return output


def is_missing(value: Any) -> bool:
    return value is None or str(value).lower() == "nan"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_transfer_paths(args) -> tuple[Path, Path]:
    if args.data_dir is not None:
        data_dir = Path(args.data_dir)
        metadata = data_dir / "metadata.json"
        candidates = [
            data_dir / "all_data_indelchanged.jsonl",
            data_dir / "all_data.jsonl",
            data_dir / "data.jsonl",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate, metadata
        raise FileNotFoundError(f"No transfer JSONL found under {data_dir}")
    if args.data is None or args.metadata is None:
        raise ValueError("Use either --data-dir or both --data and --metadata.")
    return Path(args.data), Path(args.metadata)


def cycle_loader(loader):
    while True:
        for batch in loader:
            yield batch


def move_flat_table_tokens(flat_table_tokens, device):
    for key, value in flat_table_tokens.items():
        if isinstance(value, torch.Tensor):
            flat_table_tokens[key] = value.to(device)
    return flat_table_tokens


def get_optimal_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    return roc_upper_left_threshold(labels, probs)


def calculate_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    try:
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    except ValueError:
        tn = fp = fn = tp = 0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    if len(np.unique(labels)) < 2:
        auroc = 0.5
        auprc = float(np.mean(labels)) if len(labels) else 0.0
    else:
        auroc = float(roc_auc_score(labels, probs))
        auprc = float(average_precision_score(labels, probs))
    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "Precision": float(precision),
        "Recall": float(sensitivity),
        "Threshold": float(threshold),
    }


@torch.no_grad()
def predict_target(model, loader, new_drug_idx: int, device):
    all_logits = []
    all_labels = []
    all_ids = []
    for batch in loader:
        flat = move_flat_table_tokens(batch["flat_table_tokens"], device)
        labels = batch["labels"].to(device)
        output = model(flat_table_tokens=flat, label=None)
        all_logits.append(output["logits"][:, new_drug_idx].cpu())
        all_labels.append(labels[:, new_drug_idx].cpu())
        all_ids.extend(batch["sample_ids"])
    if not all_logits:
        return torch.empty(0), torch.empty(0), []
    return torch.cat(all_logits), torch.cat(all_labels), all_ids


@torch.no_grad()
def evaluate_auprc(model, loader, new_drug_idx: int, device) -> float:
    logits, labels, _sample_ids = predict_target(model, loader, new_drug_idx, device)
    if labels.numel() == 0:
        return 0.0
    valid = ~torch.isnan(labels)
    if valid.sum() == 0 or len(np.unique(labels[valid].numpy())) < 2:
        return 0.0
    return float(average_precision_score(labels[valid].numpy(), torch.sigmoid(logits[valid]).numpy()))


@torch.no_grad()
def select_validation_threshold(model, loader, new_drug_idx: int, device) -> float:
    """Select a decision threshold from validation data only."""
    logits, labels, _sample_ids = predict_target(model, loader, new_drug_idx, device)
    if labels.numel() == 0:
        return 0.5
    valid = ~torch.isnan(labels)
    if valid.sum() == 0:
        return 0.5
    probabilities = torch.sigmoid(logits[valid]).numpy()
    return get_optimal_threshold(labels[valid].numpy(), probabilities)


@torch.no_grad()
def evaluate_full(
    model,
    loader,
    new_drug_idx: int,
    device,
    threshold: float,
    return_logits: bool = False,
):
    """Evaluate with a threshold selected previously on validation data."""
    logits, labels, all_ids = predict_target(model, loader, new_drug_idx, device)
    valid = ~torch.isnan(labels)
    if labels.numel() == 0 or valid.sum() == 0:
        metrics = {
            "AUROC": 0.0,
            "AUPRC": 0.0,
            "Sensitivity": 0.0,
            "Specificity": 0.0,
            "Precision": 0.0,
            "Recall": 0.0,
            "Threshold": float(threshold),
        }
        return (metrics, np.array([]), np.array([]), []) if return_logits else metrics
    valid_np = valid.numpy()
    valid_logits = logits[valid].numpy()
    valid_labels = labels[valid].numpy()
    valid_ids = [sid for sid, keep in zip(all_ids, valid_np) if keep]
    probs = 1.0 / (1.0 + np.exp(-valid_logits))
    metrics = calculate_metrics(valid_labels, probs, threshold)
    if return_logits:
        return metrics, valid_logits, valid_labels, valid_ids
    return metrics


def save_trainable_state(params):
    return [parameter.data.clone() for parameter in params]


def restore_trainable_state(params, state) -> None:
    with torch.no_grad():
        for parameter, saved in zip(params, state):
            parameter.data.copy_(saved)


def aggregate_results(episode_results, k) -> dict[str, Any]:
    keys = ["AUROC", "AUPRC", "Sensitivity", "Specificity", "Precision", "Recall", "Threshold"]
    summary = {"K": k}
    n = len(episode_results)
    for key in keys:
        vals = np.array([row[key] for row in episode_results], dtype=float)
        mean = float(np.mean(vals))
        ci = float(1.96 * np.std(vals) / np.sqrt(n)) if n > 1 else 0.0
        summary[f"{key}_mean"] = mean
        summary[f"{key}_ci"] = ci
        summary[key] = f"{mean:.4f} +/- {ci:.4f}"
    return summary


def stratified_split(indices: list[int], ratio: float, rng: random.Random) -> tuple[list[int], list[int]]:
    if not indices:
        return [], []
    n = max(1, int(len(indices) * ratio))
    shuffled = indices[:]
    rng.shuffle(shuffled)
    return shuffled[:n], shuffled[n:]


def linear_combination_init(
    old_embeddings: torch.Tensor,
    old_labels: list[str],
    target_drug: str,
    init_map: Optional[dict[str, dict[str, float]]],
    device,
) -> torch.Tensor:
    weights = (init_map or {}).get(target_drug, {})
    if not weights:
        weights = {label: 1.0 / len(old_labels) for label in old_labels}
    label_to_idx = {label: idx for idx, label in enumerate(old_labels)}
    out = torch.zeros(old_embeddings.shape[1], device=device)
    total = 0.0
    for label, weight in weights.items():
        if label not in label_to_idx:
            continue
        out = out + float(weight) * old_embeddings[label_to_idx[label]].to(device)
        total += float(weight)
    if total <= 0:
        return old_embeddings.mean(dim=0).to(device)
    return out / total


def expand_for_new_label(model, old_labels, target_drug, init_map, device):
    old_emb = model.label_embeddings.detach().clone().to(device)
    num_old, d_model = old_emb.shape
    new_idx = len(old_labels)
    new_emb = torch.zeros(num_old + 1, d_model, device=device)
    new_emb[:num_old] = old_emb
    init_vec = linear_combination_init(old_emb, old_labels, target_drug, init_map, device)
    new_emb[new_idx] = init_vec
    model.label_embeddings = nn.Parameter(new_emb)
    model.num_labels = num_old + 1
    return new_idx, init_vec, old_emb.std(dim=0).to(device)


def build_scratch_model(base_model, num_labels: int):
    model_cls = MuseAMRPE if isinstance(base_model, MuseAMRPE) else MuseAMR
    pe_kwargs = {}
    if isinstance(base_model, MuseAMRPE):
        pe_kwargs["pe_dim"] = base_model.pe_dim
    return model_cls(
        mutation_names=base_model.mutation_names,
        d_model=base_model.d_model,
        type_vocab_size=base_model.type_embedding.num_embeddings,
        num_heads=base_model.cross_attention.num_heads,
        dropout=base_model.cross_attention.dropout,
        cnn_layers=len(base_model.encoder),
        num_labels=num_labels,
        asl_gamma_pos=base_model.asl_gamma_pos,
        asl_gamma_neg=base_model.asl_gamma_neg,
        asl_margin=base_model.asl_margin,
        spotlight_top_k=base_model.spotlight.top_k if base_model.spotlight is not None else 0,
        use_spotlight=base_model.use_spotlight,
        use_pos_embedding=base_model.use_pos_embedding,
        **pe_kwargs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Episode-based MuseAMR transfer learning.")
    parser.add_argument("--artifact", required=True, help="Public MuseAMR artifact directory.")
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Transfer dataset dir with metadata.json and JSONL data.",
    )
    parser.add_argument("--data", default=None, help="Transfer JSONL path when not using --data-dir.")
    parser.add_argument("--metadata", default=None, help="Transfer metadata path when not using --data-dir.")
    parser.add_argument("--target-drug", action="append", dest="target_drugs")
    parser.add_argument("--output-dir", default="results/transfer")
    parser.add_argument("--mode", action="append", choices=["ours", "finetune", "no_finetune", "scratch"])
    parser.add_argument("--k-shots", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-reg", type=float, default=0.01)
    parser.add_argument("--alpha-bce", type=float, default=0.5)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument("--susceptible-ratio", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--init-combination",
        default=None,
        help="Optional JSON mapping target drug to old-label linear-combination weights.",
    )
    return parser.parse_args()


def run_one_mode(args, base_model, dataset, old_labels, target_drug, mode, output_dir, init_map):
    device = torch.device(args.device)
    model = copy.deepcopy(base_model).to(device)

    if mode == "scratch":
        labels_for_dataset = [target_drug]
        new_drug_idx = 0
        model = build_scratch_model(base_model, num_labels=1).to(device)
        init_vec = None
        init_std = None
    else:
        labels_for_dataset = old_labels + [target_drug]
        new_drug_idx, init_vec, init_std = expand_for_new_label(
            model,
            old_labels,
            target_drug,
            init_map,
            device,
        )

    # Rebuild the dataset view with the label order required by this mode.
    mode_dataset = TransferDataset(
        dataset.rows,
        dataset.label_names,
        labels_for_dataset,
        dataset.mutation_vocab,
        dataset.type_vocab,
    )

    if mode == "scratch":
        for param in model.parameters():
            param.requires_grad = True
        model.train()
        trainable_params = list(model.parameters())
    else:
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
        if mode == "ours":
            model.label_embeddings.requires_grad = True
            grad_mask = torch.zeros_like(model.label_embeddings.data)
            grad_mask[new_drug_idx] = 1.0
            model.label_embeddings.register_hook(lambda grad: grad * grad_mask)
            new_head = NewDrugHead(model.d_model, hidden_dim=args.head_hidden).to(device)
            wrapped = ModelWithNewHead(model, new_head, new_drug_idx)
            trainable_params = [model.label_embeddings] + list(new_head.parameters())
            model_for_train = wrapped
        elif mode == "finetune":
            FreezeStrategy.freeze_backbone_only(model)
            trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
            model_for_train = model
        else:
            trainable_params = []
            model_for_train = model
    if mode != "ours":
        model_for_train = model

    resistant = []
    susceptible = []
    for idx in range(len(mode_dataset)):
        label = mode_dataset[idx]["label"][new_drug_idx].item()
        if np.isnan(label):
            continue
        if label == 1.0:
            resistant.append(idx)
        else:
            susceptible.append(idx)

    rng = random.Random(args.seed)
    test_r, remain_r = stratified_split(resistant, args.test_ratio, rng)
    test_s, remain_s = stratified_split(susceptible, args.test_ratio, rng)
    val_r, episode_r = stratified_split(remain_r, args.val_ratio, rng)
    val_s, episode_s = stratified_split(remain_s, args.val_ratio, rng)
    test_indices = test_r + test_s
    val_indices = val_r + val_s
    pos_weight = torch.tensor(len(remain_s) / max(len(remain_r), 1), device=device)

    test_loader = DataLoader(
        Subset(mode_dataset, test_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=museamr_collate_fn,
    )
    val_loader = DataLoader(
        Subset(mode_dataset, val_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=museamr_collate_fn,
    )
    if mode in {"finetune", "scratch"}:
        init_state = save_trainable_state(trainable_params)

    logits_dir = output_dir / "logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    if mode == "no_finetune":
        episode_results = []
        all_ep_logits = []
        for _episode in tqdm(range(args.num_episodes), desc=f"{target_drug} no_finetune"):
            if init_vec is not None:
                with torch.no_grad():
                    model.label_embeddings.data[new_drug_idx] = (
                        init_vec + 0.01 * init_std * torch.randn_like(init_vec)
                    )
            threshold = select_validation_threshold(
                model_for_train,
                val_loader,
                new_drug_idx,
                device,
            )
            metrics, ep_logits, ep_labels, ep_ids = evaluate_full(
                model_for_train,
                test_loader,
                new_drug_idx,
                device,
                threshold,
                return_logits=True,
            )
            episode_results.append(metrics)
            all_ep_logits.append(ep_logits)
        np.savez(
            logits_dir / f"{target_drug}_no_finetune_logits.npz",
            logits=np.stack(all_ep_logits),
            labels=ep_labels,
            sample_ids=np.array(ep_ids),
        )
        summary = aggregate_results(episode_results, k="none")
        pd.DataFrame(episode_results).to_csv(output_dir / f"{target_drug}_no_finetune_episodes.csv")
        return [summary]

    summaries = []
    for k in args.k_shots:
        episode_results = []
        all_ep_logits = []
        for _episode in tqdm(range(args.num_episodes), desc=f"{target_drug} K={k} {mode}"):
            if mode in {"finetune", "scratch"}:
                restore_trainable_state(trainable_params, init_state)
            if init_vec is not None:
                with torch.no_grad():
                    model.label_embeddings.data[new_drug_idx] = (
                        init_vec + 0.01 * init_std * torch.randn_like(init_vec)
                    )
            if mode == "ours":
                for layer in model_for_train.new_head.net.modules():
                    if isinstance(layer, nn.Linear):
                        layer.reset_parameters()

            support_r = random.sample(episode_r, min(k, len(episode_r)))
            support_s = random.sample(episode_s, min(args.susceptible_ratio * k, len(episode_s)))
            support_indices = support_r + support_s
            support_loader = DataLoader(
                Subset(mode_dataset, support_indices),
                batch_size=min(args.batch_size, max(1, len(support_indices))),
                shuffle=True,
                num_workers=0,
                collate_fn=museamr_collate_fn,
            )
            support_iter = cycle_loader(support_loader)
            episode_batch_size = min(args.batch_size, max(1, len(support_indices)))
            steps_per_epoch = int(np.ceil(max(1, len(support_indices)) / episode_batch_size))
            max_steps = args.max_steps or max(1, args.epochs * steps_per_epoch)
            eval_interval = max(1, min(10, max_steps // 10))
            optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
            best_val_auprc = -1.0
            patience_counter = 0
            best_state = None

            for step in range(max_steps):
                batch = next(support_iter)
                flat = move_flat_table_tokens(batch["flat_table_tokens"], device)
                labels = batch["labels"].to(device)
                output = model_for_train(flat_table_tokens=flat, label=None)
                logits = output["logits"][:, new_drug_idx]
                target = labels[:, new_drug_idx]
                valid = ~torch.isnan(target)
                if valid.sum() == 0:
                    continue
                logits = logits[valid]
                target = target[valid]
                loss_bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
                loss_rank = torch.tensor(0.0, device=device)
                if mode == "ours":
                    pos_logits = logits[target == 1]
                    neg_logits = logits[target == 0]
                    if len(pos_logits) > 0 and len(neg_logits) > 0:
                        diff = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
                        loss_rank = F.relu(args.ranking_margin - diff).mean()
                if init_vec is not None:
                    loss_reg = args.lambda_reg * torch.sum(
                        (model.label_embeddings[new_drug_idx] - init_vec) ** 2
                    )
                else:
                    loss_reg = 0.0
                if mode == "ours":
                    loss = loss_rank + args.alpha_bce * loss_bce + loss_reg
                else:
                    loss = loss_bce + loss_reg

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()

                if (step + 1) % eval_interval == 0:
                    val_auprc = evaluate_auprc(model_for_train, val_loader, new_drug_idx, device)
                    if val_auprc > best_val_auprc:
                        best_val_auprc = val_auprc
                        patience_counter = 0
                        best_state = save_trainable_state(trainable_params)
                    else:
                        patience_counter += 1
                        if patience_counter >= args.patience:
                            break

            if best_state is not None:
                restore_trainable_state(trainable_params, best_state)

            threshold = select_validation_threshold(
                model_for_train,
                val_loader,
                new_drug_idx,
                device,
            )
            metrics, ep_logits, ep_labels, ep_ids = evaluate_full(
                model_for_train,
                test_loader,
                new_drug_idx,
                device,
                threshold,
                return_logits=True,
            )
            episode_results.append(metrics)
            all_ep_logits.append(ep_logits)

        summary = aggregate_results(episode_results, k)
        summaries.append(summary)
        pd.DataFrame(episode_results).to_csv(output_dir / f"{target_drug}_K{k}_{mode}_episodes.csv")
        np.savez(
            logits_dir / f"{target_drug}_K{k}_{mode}_logits.npz",
            logits=np.stack(all_ep_logits),
            labels=ep_labels,
            sample_ids=np.array(ep_ids),
        )
    return summaries


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path, metadata_path = resolve_transfer_paths(args)
    rows = load_jsonl(data_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    label_names = metadata.get("label_names", [])
    target_drugs = args.target_drugs or TARGET_DRUGS
    modes = args.mode or ["ours", "finetune", "no_finetune", "scratch"]
    if args.init_combination:
        init_map = json.loads(Path(args.init_combination).read_text(encoding="utf-8"))
    else:
        init_map = None

    module = load_museamr_checkpoint(args.artifact, map_location=args.device)
    base_model = module.model.to(args.device)
    old_labels = json.loads((Path(args.artifact) / "labels.json").read_text(encoding="utf-8"))
    mutation_vocab = json.loads((Path(args.artifact) / "mutation_vocab.json").read_text(encoding="utf-8"))
    type_vocab = json.loads((Path(args.artifact) / "type_vocab.json").read_text(encoding="utf-8"))

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "artifact": str(args.artifact),
        "data": str(data_path),
        "metadata": str(metadata_path),
        "target_drugs": target_drugs,
        "modes": modes,
        "k_shots": args.k_shots,
        "num_episodes": args.num_episodes,
        "epochs": args.epochs,
        "susceptible_ratio": args.susceptible_ratio,
        "validation_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "threshold_selection": "validation_roc_upper_left",
        "seed": args.seed,
    }
    (output_root / "transfer_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    base_dataset = TransferDataset(rows, label_names, label_names, mutation_vocab, type_vocab)
    all_rows = []
    for target_drug in target_drugs:
        if target_drug in old_labels:
            raise ValueError(f"{target_drug} is already present in the artifact labels.")
        if target_drug not in label_names:
            raise ValueError(f"{target_drug} is missing from transfer metadata labels.")
        for mode in modes:
            mode_dir = output_root / f"{target_drug}_{mode}"
            mode_dir.mkdir(parents=True, exist_ok=True)
            summaries = run_one_mode(
                args,
                base_model,
                base_dataset,
                old_labels,
                target_drug,
                mode,
                mode_dir,
                init_map,
            )
            for summary in summaries:
                all_rows.append({"Drug": target_drug, "Mode": mode, **summary})
            pd.DataFrame(summaries).to_csv(mode_dir / f"{target_drug}_{mode}_all_results.csv", index=False)

    summary = pd.DataFrame(all_rows)
    summary.to_csv(output_root / "transfer_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
