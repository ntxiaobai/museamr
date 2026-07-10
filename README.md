# MuseAMR

MuseAMR is the public implementation accompanying *Robust AI Framework for Comprehensive Tuberculosis Drug Resistance Profiling with Rapid Adaptability*. It jointly predicts resistance to nine anti-tuberculosis drugs from whole-genome mutation profiles and supports cross-regional validation, regional adaptation, clinical resistance profiling, and transfer to emerging drugs.

## Model

MuseAMR contains four components:

1. A mutation semantic embedding module that represents each mutation using gene semantics, mutation type, and relative position. Gene embeddings are initialized with GloVe, mutation types use a learnable embedding, and positions use sinusoidal encoding.
2. A stack of 1D residual convolutional blocks for deep feature extraction.
3. A gating module that selects the Top-K mutation features.
4. A drug-mutation cross-attention module in which learnable drug embeddings are queries and selected mutation features are keys and values. A shared classification head predicts resistance or susceptibility for every drug.

The standard MuseAMR embedding dimension is 768.

MuseAMR(PE) extends the mutation representation with protein embeddings from ESMC-300M. Complete protein sequences are encoded, mean-pooled, and added to the corresponding mutation embeddings. The MuseAMR(PE) embedding dimension is 960. Protein embeddings are generated for mutations in Tier 1 genes defined by the WHO Catalogue.

## Study Protocol

### Datasets and evaluation

The primary dataset contains 10,886 isolates and is evaluated using 5-fold cross-validation. Within each fold, 72% of isolates are used for training, 8% for validation, and 20% for testing. The external validation dataset contains 18,334 isolates collected from 25 independent studies and is evaluated across six geographic regions.

Performance is assessed using AUROC, AUPRC, sensitivity, and specificity. For every model and endpoint, the classification threshold is selected on validation data at the ROC point closest to the upper-left corner and applied unchanged to test data. External validation uncertainty is estimated using 500 bootstrap resamples and reported with 95% confidence intervals.

Drug-level predictions are combined into WHO-aligned clinical resistance categories:

- HR-TB: INH resistant and RIF susceptible.
- RR-TB: RIF resistant.
- MDR-TB: resistant to both INH and RIF.
- pre-XDR-TB: resistant to RIF and at least one fluoroquinolone, LEV or MXF.

### Training configuration

| Setting | MuseAMR | MuseAMR(PE) |
| --- | ---: | ---: |
| Embedding dimension | 768 | 960 |
| Residual blocks | 6 | 6 |
| Spotlight Top-K | 32 | 32 |
| Attention heads | 8 | 8 |
| Dropout | 0.35 | 0.35 |
| Learning rate | `5e-5` | `5e-5` |
| Weight decay | 0.5 | 0.5 |
| Gradient clipping | 0.5 | 0.5 |
| Maximum epochs | 100 | 100 |

MuseAMR uses Asymmetric Loss with `gamma_pos=0.0`, `gamma_neg=4.0`, and margin `m=0.05`. ReduceLROnPlateau is used for learning-rate scheduling. Validation Macro-AUPRC is monitored for early stopping with a patience of 20 epochs, and the best-performing checkpoint is retained.

Training uses a batch size of 4 with gradient accumulation over 8 steps, producing an effective batch size of 32. Experiments use DeepSpeed-accelerated Bfloat16 mixed precision on a single NVIDIA RTX 4080 Super GPU. Mutation-order augmentation adds shuffled instances at a ratio of 1:2 relative to the original samples.

### Regional adaptation

Regional fine-tuning uses 10% or 50% of local samples. Mutation embeddings, residual blocks, and the gating module are frozen, while cross-attention and classifier layers remain trainable.

### Emerging-drug transfer

Transfer learning is evaluated for bedaquiline, delamanid, and linezolid using `k=5` and `k=20` resistant isolates. Each episode contains `k` resistant and `5k` susceptible isolates. The pretrained backbone is frozen, the target-drug embedding is initialized as a learnable linear combination of the original nine drug embeddings, and the classification head remains trainable. Transfer uses BCEWithLogitsLoss, Top-K 128, a learning rate of `1e-5`, and 10 training epochs. Performance is compared with models trained from scratch.

### Interpretation and ablation

Integrated Gradients uses a placeholder input with no valid mutations as the baseline. Attribution is calculated separately for every drug, stratified by TP, FP, TN, and FN outcomes, averaged within each group, and ranked to identify the top 20 mutations by absolute contribution.

The ablation study includes:

- NoGlv: removal of GloVe initialization.
- NoLabelEmb: removal of semantic drug-label embeddings.
- NoPE: removal of positional encoding.
- NoSP: removal of the feature-selection gating module.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Optional dependencies:

```bash
python -m pip install -e ".[pe]"
python -m pip install -e ".[pe-precompute]"
python -m pip install -e ".[interpret]"
python -m pip install -e ".[distributed]"
python -m pip install -e ".[dev]"
```

## Data format

Training data are stored as JSONL records:

```json
{"sample_id": "example-001", "mutation_feature": ["rpoB_S450L"], "labels": [1, 0, null]}
```

Supported mutation examples include SNPs (`rpoB_S450L`), negative-coordinate or promoter mutations (`fabG1_c-15t`), and indels (`rpoB_450_fsins`). Missing phenotypes can be represented as `null` or `NaN` and are masked during loss calculation and evaluation.

Cross-validation splits use:

```json
{"fold_0": {"train": ["sample-a"], "val": ["sample-b"], "test": ["sample-c"]}}
```

## Software check

The files under `examples/` are synthetic fixtures for checking the software path.

```bash
PYTHONPATH=src python scripts/train.py --config configs/museamr.yaml --fold 0 --device cpu --fast-dev-run
PYTHONPATH=src python scripts/train.py --config configs/museamr_pe.yaml --fold 0 --device cpu --fast-dev-run
python -m pytest
```

## Artifact format

Training writes versioned artifacts containing:

```text
artifact/
├── model.ckpt
├── manifest.json
├── mutation_vocab.json
├── type_vocab.json
├── labels.json
├── config.yaml
└── SHA256SUMS
```

Artifacts are loaded with `museamr.artifacts.load_museamr_checkpoint()`, which verifies the checkpoint hash and uses strict weight loading.

## Citation

Liu C, Zhu H, Wang X, Li Y, Wang H, Yang Y. *Robust AI Framework for Comprehensive Tuberculosis Drug Resistance Profiling with Rapid Adaptability*. Unpublished manuscript.
