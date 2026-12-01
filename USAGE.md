# How to use the code with the data

This guide takes you from the raw inventory in `data/` to the trained models and the
numbers reported in the article. Run all commands **from the repository root**. Every
output goes to `results/`, and nothing in `data/` is ever modified.

Contents

1. [Install](#1-install)
2. [The data](#2-the-data)
3. [Pipeline overview](#3-pipeline-overview)
4. [Step by step](#4-step-by-step)
5. [What ends up in `results/`](#5-what-ends-up-in-results)
6. [Using your own data](#6-using-your-own-data)
7. [Troubleshooting](#7-troubleshooting)

---

## 1. Install

Python 3.11 is recommended (TensorFlow 2.13 supports 3.8–3.11).

```bash
conda create -n ffsm python=3.11
conda activate ffsm
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` registers the `ffsm` package in editable mode, so that
`python -m ffsm....` works from anywhere. If you prefer not to install it, put `src` on
the path instead:

```powershell
$env:PYTHONPATH = "src"        # PowerShell
```

```bash
export PYTHONPATH=src          # bash
```

Two harmless messages appear at import time: TensorFlow Addons prints an
end-of-life `UserWarning` (it is used only for `StochasticDepth`), and TensorFlow
prints a `cpu_feature_guard` note on CPU.

## 2. The data

| File | Content | In git |
| --- | --- | --- |
| `data/raw/features.csv` | 597 inventory points × target `fld_n_fld` (1 = flood, 0 = non-flood) + 16 conditioning factors | yes |
| `data/raw/flood_n_flood.csv` | the same 597 points, row-aligned, with projected coordinates `long`/`lat` (UTM 31N, metres) | yes |
| `data/raw/Scores.csv` | information gain ratio of the 14 candidate factors | yes |
| `data/splits/fixed_split.json` | row indices of the shared 70/30 split (seed 42: 417 development / 180 test) | yes |
| `data/splits/train_fixed.csv`, `test_fixed.csv` | the same split as tables (for inspection) | yes |
| `data/external/All_Datapoints.csv` | every 30 m cell of the basin with the same factors + `X`,`Y` (≈293 MB) | **no**, see [data/external/README.md](data/external/README.md) |

The column meanings are listed in [data/README.md](data/README.md). In short:

* **Modelled factors (13):** `TPI`, `lithology_raster`*, `STI`, `TWI1`, `LULC1`*,
  `Slope1`, `HillShade1`, `Hdistance1`, `Curvature1`, `Aspect1`, `NDVI0`,
  `rainfall1`, `DEM` (* = categorical, one-hot encoded).
* **Dropped:** `SPI`, `TRI` (VIF pre-screen) and `Acc2` (flow accumulation, collinear
  with TWI and the lowest IGR of the flagged pair).
* One-hot lithology (3) + LULC (5) + 11 Min-Max-scaled continuous factors = **19 model
  inputs**.

The coordinates are used **only** to build the spatial-CV blocks, never as inputs. When
the data are loaded, `data_utils.load_original()` checks row by row that the coordinate
file is aligned with `features.csv`.

## 3. Pipeline overview

```
data/raw ──► preprocessing ──► models ──────────► evaluation
                                │  │                  ▲
                                │  └► validation ─────┤
                                ├──► xai              │
                                └──► mapping ─────────┘ (+ data/external)
```

| Step | Command | Main outputs (in `results/`) | Time (CPU) |
| --- | --- | --- | --- |
| 0 | `ffsm.preprocessing.make_fixed_split` | `data/splits/*` (already provided) | seconds |
| 1 | `ffsm.preprocessing.screening_by_partition` | `screening_by_partition.csv` | seconds |
| 2 | `ffsm.models.rf_baseline` / `vit_opt` / `tabtransformer` | `rf_baseline/`, `vit_opt/`, `tabtransformer/` | min |
| 3 | `ffsm.validation.spatial_cv`, `rf_spatial_cv` | `*_spatial_cv/`, `*_spatial_cv_grid/` | 10s of min |
| 3b | `ffsm.validation.summarize_grid_scv` | `scv_grid_summary.csv` | seconds |
| 3c | `ffsm.validation.scv_foldwise_selection` | `foldwise_selection/` | min |
| 4 | `ffsm.evaluation.compute_statistical_tests` | `bootstrap_confidence_intervals.csv` | seconds |
| 5 | `ffsm.xai.xai_importance`, `ffsm.xai.compute_all_shap` | `<run>/xai/importance/`, `xai_shap_all_models.csv` | min (SHAP is slow) |
| 6 | `ffsm.mapping.predict_basin` | `basin_predictions_stride4.npz`, `basin_susceptibility_stride4.csv` | min |
| 7 | `ffsm.evaluation.audit_runs` | `zonation_shares.csv`, `scv_pooled_summary.csv` | seconds |

Each script checks its inputs and names the missing file if you run it too early.

## 4. Step by step

### Step 0: fixed split (already done)

`data/splits/` already holds the shared split. Recreate it only if you change the data:

```bash
python -m ffsm.preprocessing.make_fixed_split --test-size 0.3 --seed 42 --force
```

### Step 1: factor screening

Recomputes IGR, Spearman and stepwise VIF on the full inventory, on the development set
and on each spatial-CV training partition. This checks that the factor exclusion does
not depend on test data.

```bash
python -m ffsm.preprocessing.screening_by_partition
```

Outputs: `results/screening_by_partition.csv`, `results/screening_spearman_dev.csv`

### Step 2: train the three models on the fixed split

```bash
python -m ffsm.models.rf_baseline
python -m ffsm.models.vit_opt --epochs 100
python -m ffsm.models.tabtransformer --epochs 100
```

Each run writes `results/<run>/`: `config.json`, `train_config.json`,
`preprocessor.joblib`, the model (`model.joblib` or `model.weights.h5` +
`best_model.weights.h5`), `history.csv`, `metrics.json` and `predictions_test.csv`.

Use `--out results/<name>` for extra runs (e.g. another seed). Neural runs can differ
slightly between machines because TensorFlow on CPU or GPU is not bit-for-bit
deterministic.

### Step 3: spatial cross-validation

Two designs, five folds each, with preprocessing refitted inside every fold:

```bash
# Sector SCV: 5 K-means blocks, leave-one-block-out (two blocks contain one class only)
python -m ffsm.validation.spatial_cv --model vit --blocks 5 --epochs 100
python -m ffsm.validation.spatial_cv --model tabtransformer --blocks 5 --epochs 100
python -m ffsm.validation.rf_spatial_cv --blocks 5

# Grid-block SCV: 5 km cells assigned to 5 class-balanced folds
python -m ffsm.validation.spatial_cv --model vit --scheme grid --out results/vit_spatial_cv_grid
python -m ffsm.validation.spatial_cv --model tabtransformer --scheme grid --out results/tabtransformer_spatial_cv_grid
python -m ffsm.validation.rf_spatial_cv --scheme grid --out results/rf_spatial_cv_grid

python -m ffsm.validation.summarize_grid_scv
```

Outputs: `results/<run>/spatial_cv_metrics.csv`, `spatial_cv_summary.json`,
`folds/fold_XX/`, and from the last command `results/scv_grid_summary.csv`
(per-fold and pooled grid-block metrics).
A fold whose held-out block has only one class gets `ROC-AUC = nan`, and that fold is
left out of the AUC mean.

**Fold-wise factor screening (sensitivity check).** The runs above use the factor set
chosen on the whole inventory. The next command repeats the screening inside every fold
of both designs, on that fold's training data only (same rule: Spearman |r_s| ≥ 0.70,
lower-IGR factor of a flagged pair dropped unless both IGR > 0.05). It then retrains all
three models on each fold whose selection differs: once with the global set (a rerun
that must reproduce the stored predictions) and once with the fold-wise set. Folds whose
selection is unchanged keep their stored predictions.

```bash
python -m ffsm.validation.scv_foldwise_selection            # both designs
python -m ffsm.validation.scv_foldwise_selection --scheme kmeans
```

Outputs: `results/foldwise_selection/fold_screening.csv` (excluded factors and IGR per
fold), `fold_metrics.csv` (per-fold metrics: stored, rerun, fold-wise), `summary.csv`
(fold-mean and pooled out-of-fold metrics with model ranks) and the retrained folds in
`runs/`.

### Step 4: statistical comparison on the held-out set

DeLong tests for paired AUCs, McNemar tests, and bootstrap 95 % CIs (2,000 resamples):

```bash
python -m ffsm.evaluation.compute_statistical_tests > results/statistical_tests_output.txt
```

Outputs: `results/bootstrap_confidence_intervals.csv` (+ the console log you redirected)

### Step 5: interpretation (permutation importance and SHAP)

Factor-level permutation importance of the two Transformers on the development set
(15 repeats, seed 42):

```bash
python -m ffsm.xai.xai_importance --model vit
python -m ffsm.xai.xai_importance --model tabtransformer
```

Outputs: `results/<run>/xai/importance/feature_importance_raw.csv` (one row per factor),
`feature_importance_transformed.csv` (per encoded column, reference only) and
`importance_info.json`. At factor level every encoded column of a factor is shuffled with
**one** row permutation, so the one-hot indicators of lithology and LULC move together
and each point receives another point's complete category. Summing the per-column values
of a categorical factor is not a valid factor importance.

SHAP for all three models (RF: TreeExplainer; ViT, FTT: KernelExplainer) on the test
split:

```bash
python -m ffsm.xai.compute_all_shap
```

Outputs: `results/xai_shap_all_models.csv` (mean |SHAP| per factor and model) and
`results/shap_values_test.npz` (per-point SHAP values of the three models).

The RF impurity importance (MDI) is computed in step 7.

### Step 6: susceptibility over the basin

First copy `All_Datapoints.csv` into `data/external/`
([details](data/external/README.md)). Then:

```bash
python -m ffsm.mapping.predict_basin --stride 4
```

This predicts 501,818 cells (every fourth valid cell) with the three models.

Outputs: `results/basin_predictions_stride4.npz` (cache of the scores and coordinates:
delete it to force new predictions) and `results/basin_susceptibility_stride4.csv`
(`X`, `Y` in EPSG:32631, plus the score and class of each model; load it in a GIS as
delimited text to draw the maps).

The classes are fixed score intervals: very low < 0.15 ≤ low < 0.35 ≤ moderate < 0.65 ≤
high < 0.85 ≤ very high. The scores are relative susceptibility scores, not calibrated
probabilities.

### Step 7: audit summaries

```bash
python -m ffsm.evaluation.audit_runs
```

Outputs: `results/zonation_shares.csv` (area share of each class),
`results/scv_pooled_summary.csv` (pooled out-of-fold sector-SCV metrics),
`results/rf_baseline/rf_mdi_leaves.json` (RF Gini importance and tree size),
`results/audit_runs_log.txt` (also repeats the rank-based DeLong, paired-bootstrap ΔAUC
and exact McNemar tests)

## 5. What ends up in `results/`

```
results/
├── vit_opt/  tabtransformer/  rf_baseline/        held-out runs (+ xai/importance/)
├── vit_spatial_cv/  tabtransformer_spatial_cv/  rf_spatial_cv/             sector SCV
├── vit_spatial_cv_grid/  tabtransformer_spatial_cv_grid/  rf_spatial_cv_grid/  grid SCV
├── foldwise_selection/          fold-wise factor screening + retrained folds
├── basin_predictions_stride4.npz   basin_susceptibility_stride4.csv
├── screening_by_partition.csv   screening_spearman_dev.csv
├── bootstrap_confidence_intervals.csv   statistical_tests_output.txt
├── scv_grid_summary.csv   scv_pooled_summary.csv   zonation_shares.csv
├── xai_shap_all_models.csv   shap_values_test.npz
└── audit_runs_log.txt
```

To keep the outputs somewhere else (e.g. another disk), set `FFSM_RESULTS_DIR`. The data
folder can be moved the same way with `FFSM_DATA_DIR`:

```powershell
$env:FFSM_RESULTS_DIR = "D:\ffsm_results"
```

## 6. Using your own data

1. Build `features.csv` with the same column names (target `fld_n_fld`; the factor names
   above) and a row-aligned coordinate file with `long`, `lat` (projected metres) and
   `fld_n_fld`. Put both in `data/raw/`.
2. If your factors differ, edit `CATEGORICAL_FEATURES` and `DROP_FEATURES` in
   `src/ffsm/data_utils.py` (and `FEATURE_COLUMNS` in `src/ffsm/mapping/predict_basin.py`).
3. Recreate the split: `python -m ffsm.preprocessing.make_fixed_split --force`.
4. Run steps 1–7. For the basin step, export your grid with the same factor columns plus
   `X`, `Y`.

## 7. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'ffsm'` | run `pip install -e .` or set `PYTHONPATH=src` |
| `Could not locate the original features.csv` | the file must be at `data/raw/features.csv` (or set `FFSM_DATA_DIR`) |
| `Fixed split metadata not found` | run step 0 |
| `Model weights not found` / `Preprocessor not found` | train the model first (step 2), or pass `--artifacts results/<run>` |
| `Missing results/basin_predictions_stride4.npz` | run `predict_basin --stride 4` before `audit_runs` |
| `FileNotFoundError: ... All_Datapoints.csv` | copy the basin grid into `data/external/` |
