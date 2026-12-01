# Flash Flood Susceptibility Mapping with a Vision Transformer

Code and data for flash flood susceptibility mapping in the Wadi M'Zab basin
(Ghardaïa, Algeria).

Three models are trained on the same flood inventory (597 surveyed points: 299 flood,
298 non-flood) and 13 geo-environmental conditioning factors, which are encoded as 19
model inputs:

| Model | Idea |
| --- | --- |
| **Vision Transformer (ViT)** | the 19 inputs are cut into 1-D patches (P = 7), plus a `[CLS]` token; 6 blocks, 8 heads |
| **Feature-Token Transformer (FTT / TabTransformer)** | one embedding token per input; 3 blocks, 4 heads |
| **Random Forest (RF)** | baseline: 200 trees, depth 10, balanced class weights |

The models are evaluated on a fixed 70/30 hold-out split and on two spatial
cross-validation designs (K-means sector blocks and 5 km grid blocks), compared with
DeLong, McNemar and bootstrap tests, interpreted with permutation importance and SHAP,
and then applied to the whole basin to obtain relative susceptibility scores.

This repository contains only the code that produces the results reported in the
article. Code that only drew figures or formatted tables was left out.

> **How to run everything: see [USAGE.md](USAGE.md).**

## Repository layout

```
ffsm-vit-wadi-mzab/
├── README.md                 this file
├── USAGE.md                  step-by-step guide: data -> models -> results
├── requirements.txt          pinned Python dependencies
├── pyproject.toml            makes `src/ffsm` installable (pip install -e .)
│
├── data/                     INPUTS (read only)
│   ├── raw/                  flood inventory + conditioning factors (features.csv, ...)
│   ├── splits/               the fixed train/test split shared by every model
│   └── external/             basin grid for mapping (large, not kept in git)
│
├── src/ffsm/                 CODE (Python package)
│   ├── paths.py              the only place where folders are defined
│   ├── data_utils.py         loading, leak-free preprocessing, spatial blocks
│   ├── utils.py              seeds, metrics, JSON / prediction I/O
│   ├── preprocessing/        fixed split, factor screening (IGR, Spearman, VIF)
│   ├── models/               vit_opt.py, tabtransformer.py, rf_baseline.py
│   ├── validation/           spatial cross-validation (K-means and grid blocks),
│   │                         fold-wise screening check
│   ├── evaluation/           DeLong / McNemar / bootstrap tests, RF MDI, zonation shares,
│   │                         pooled SCV metrics
│   ├── xai/                  permutation importance and SHAP
│   └── mapping/              basin-wide susceptibility scores and classes
│
└── results/                  OUTPUTS (created by you, ignored by git)
```

## Quick start

```bash
pip install -r requirements.txt
pip install -e .
python -m ffsm.models.rf_baseline
```

The full pipeline, the order of the steps and the expected outputs are described in
[USAGE.md](USAGE.md).

## Protocol guarantees

1. **Split first.** The inventory is split into development (417) and test (180) sets
   *before* any preprocessing. Scaling and one-hot encoding are fitted on training data
   only, both for the hold-out split and inside every spatial-CV fold.
2. **One shared split.** All three models read the same `data/splits/fixed_split.json`.
3. **Coordinates are used only for spatial blocks.** They are never model inputs.
4. **Fixed hyperparameters.** No tuning was done; the values are set in each model
   script and saved to `results/<run>/config.json`.
5. **Fold-wise screening check.** Factor screening is repeated inside each spatial-CV
   fold on that fold's training data (`ffsm.validation.scv_foldwise_selection`), and
   folds whose factor set changes are retrained with it.
