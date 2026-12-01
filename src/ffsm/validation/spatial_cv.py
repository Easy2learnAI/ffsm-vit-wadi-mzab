# -*- coding: utf-8 -*-
"""
spatial_cv.py - spatial cross-validation for the ViT or the TabTransformer.

Why spatial CV
--------------
A random train/test split lets points that are spatial neighbours fall into
both sides, which inflates scores because nearby flood points share almost
identical environmental features.  Here the study area is partitioned into
``n_blocks`` spatial blocks with KMeans on the projected ``long``/``lat``
coordinates, and each block is held out once (leave-one-block-out).  Every
fold re-fits the preprocessing on its own training blocks only, so there is no
leakage through the encoder or scaler either.

Usage
-----
    python -m ffsm.validation.spatial_cv --model vit
    python -m ffsm.validation.spatial_cv --model tabtransformer --blocks 5 --epochs 100
    python -m ffsm.validation.spatial_cv --model vit --blocks 6 --seed 7 --out results/vit_spatial

Outputs (under ``--out``)
-------------------------
folds/fold_<k>/{config.json, metrics.json, predictions_test.csv, training_log.csv}
spatial_cv_metrics.csv      per-fold metrics table
spatial_cv_summary.json     mean/std of every metric
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import tensorflow as tf

from ffsm import data_utils as du
from ffsm import paths
from ffsm.utils import (
    binary_classification_metrics,
    ensure_dir,
    predict_probabilities,
    save_json,
    save_predictions_csv,
    set_global_seed,
    utc_timestamp,
)

ARTIFACTS_ROOT = paths.RESULTS_DIR                # every run writes to results/<run>


# =============================================================================
# MODEL ADAPTER
# =============================================================================

@dataclass
class Adapter:
    name: str
    build: Any               # build_model(n_features, params) -> model
    compile: Any             # compile_model(model, lr) -> model
    make_callbacks: Any      # create_callbacks(dir, monitor, patience) -> list
    make_dataset: Any        # make_dataset(x, y, batch, shuffle, buffer, augment)
    params: Dict[str, Any]
    input_kind: str
    outputs_logits: bool
    expects_3d: bool


def get_adapter(model_name: str) -> Adapter:
    if model_name == "vit":
        from ffsm.models import vit_opt as m
        return Adapter("vit", m.build_model, m.compile_model, m.create_callbacks,
                       m.make_dataset, dict(m.MODEL_PARAMS), m.INPUT_KIND,
                       m.OUTPUTS_LOGITS, m.INPUT_KIND == "sequence")
    if model_name == "tabtransformer":
        from ffsm.models import tabtransformer as m
        return Adapter("tabtransformer", m.build_model, m.compile_model,
                       m.create_callbacks, m.make_dataset, dict(m.MODEL_PARAMS),
                       m.INPUT_KIND, m.OUTPUTS_LOGITS, m.INPUT_KIND == "sequence")
    raise ValueError(f"Unknown model '{model_name}'. Use 'vit' or 'tabtransformer'.")


def _shape_input(x: np.ndarray, expects_3d: bool) -> np.ndarray:
    return x.reshape(-1, x.shape[-1], 1) if expects_3d else x


# =============================================================================
# ONE FOLD
# =============================================================================

def run_fold(adapter: Adapter, train_df: pd.DataFrame, test_df: pd.DataFrame,
             feature_cols: List[str], block: int, out_dir: str,
             epochs: int, batch_size: int, learning_rate: float,
             patience: float, seed: int, augment: bool) -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split

    fold_dir = ensure_dir(os.path.join(out_dir, "folds", f"fold_{block:02d}"))

    # ---- fit preprocessing on this fold's training blocks only -----------
    pre = du.fit_preprocessor(train_df, feature_cols)
    X_train, feature_names = du.transform_features(pre, train_df, feature_cols)
    X_test, _ = du.transform_features(pre, test_df, feature_cols)
    y_train_all = train_df[du.TARGET_COLUMN].to_numpy().astype(np.float32)
    y_test = test_df[du.TARGET_COLUMN].to_numpy().astype(np.float32)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train_all, test_size=0.20, stratify=y_train_all,
        random_state=seed, shuffle=True)

    X_tr = _shape_input(X_tr, adapter.expects_3d)
    X_val = _shape_input(X_val, adapter.expects_3d)
    y_tr = y_tr.reshape(-1, 1)
    y_val = y_val.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    set_global_seed(seed)
    model = adapter.build(X_train.shape[1], adapter.params)
    adapter.compile(model, learning_rate)

    train_ds = adapter.make_dataset(X_tr, y_tr, batch_size, True, 1000, augment)
    val_ds = adapter.make_dataset(X_val, y_val, batch_size, False)
    callbacks = adapter.make_callbacks(fold_dir, "val_roc_auc", patience, "max")
    model.fit(train_ds, validation_data=val_ds, epochs=epochs,
              callbacks=callbacks, verbose=0)

    y_prob = predict_probabilities(model, X_test,
                                   outputs_logits=adapter.outputs_logits,
                                   expects_3d_input=adapter.expects_3d,
                                   )
    y_true = y_test.ravel().astype(int)
    metrics = binary_classification_metrics(y_true, y_prob)
    metrics.update(block=block, n_train=len(y_tr), n_val=len(y_val),
                   n_test=len(y_test), n_features=int(X_train.shape[1]),
                   n_positive_test=int(y_true.sum()),
                   test_minority=(min(int(y_true.sum()), int((1 - y_true).sum()))))

    du.save_preprocessor(pre, os.path.join(fold_dir, "preprocessor.joblib"))
    model.save_weights(os.path.join(fold_dir, "model.weights.h5"))
    save_json(metrics, os.path.join(fold_dir, "metrics.json"))
    save_json({"feature_names": feature_names, "block": block,
               "n_features": int(X_train.shape[1])},
              os.path.join(fold_dir, "config.json"))
    save_predictions_csv(y_true, y_prob, os.path.join(fold_dir, "predictions_test.csv"),
                         extra={"long": test_df["long"], "lat": test_df["lat"]}
                         if du.has_coordinates(test_df) else None)
    return metrics


# =============================================================================
# MAIN
# =============================================================================

def run(model_name: str, n_blocks: int = 5, epochs: int = 100,
        batch_size: int = 32, learning_rate: float = 1e-3, patience: int = 15,
        seed: int = du.RANDOM_STATE, augment: bool = True,
        out_dir: Optional[str] = None, scheme: str = "kmeans",
        cell_size: float = 5000.0) -> Dict[str, Any]:
    out_dir = ensure_dir(out_dir or os.path.join(ARTIFACTS_ROOT,
                                                 f"{model_name}_spatial_cv"))
    adapter = get_adapter(model_name)
    df = du.load_original()
    feature_cols = du.raw_feature_columns(df)

    if not du.has_coordinates(df):
        raise ValueError("Spatial CV requires coordinates; none were loaded.")

    if scheme == "grid":
        labels = du.assign_grid_folds(df[du.COORDINATE_COLUMNS].to_numpy(),
                                      df[du.TARGET_COLUMN].to_numpy(),
                                      n_blocks, cell_size, seed)
        scheme_label = f"{n_blocks} class-balanced folds of {cell_size / 1000:g} km grid cells"
    else:
        labels = du.assign_spatial_blocks(df[du.COORDINATE_COLUMNS].to_numpy(),
                                          n_blocks, seed)
        scheme_label = f"{n_blocks} KMeans blocks"
    print("=" * 78)
    print(f"Spatial cross-validation - {model_name} ({scheme_label})")
    print("=" * 78)

    rows: List[Dict[str, Any]] = []
    for block in range(n_blocks):
        test_mask = labels == block
        train_df = df.loc[~test_mask].reset_index(drop=True)
        test_df = df.loc[test_mask].reset_index(drop=True)
        if len(test_df) == 0 or len(train_df) == 0:
            continue
        print(f"[fold {block}] train={len(train_df)} test={len(test_df)} "
              f"test_pos={int(test_df[du.TARGET_COLUMN].sum())}")
        metrics = run_fold(adapter, train_df, test_df, feature_cols, block,
                           out_dir, epochs, batch_size, learning_rate,
                           patience, seed, augment)
        rows.append(metrics)
        print(f"[fold {block}] ROC-AUC = {metrics['roc_auc']:.4f}")

    metrics_df = pd.DataFrame(rows).sort_values("block").reset_index(drop=True)
    csv_path = os.path.join(out_dir, "spatial_cv_metrics.csv")
    metrics_df.to_csv(csv_path, index=False)

    metric_cols = ["roc_auc", "accuracy", "precision", "recall", "f1"]
    summary = {
        "model": model_name,
        "n_blocks": int(n_blocks),
        "scheme": scheme,
        "cell_size": float(cell_size) if scheme == "grid" else None,
        "n_folds": int(len(metrics_df)),
        "epochs": int(epochs),
        "seed": int(seed),
        "timestamp": utc_timestamp(),
    }
    for col in metric_cols:
        values = metrics_df[col].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        summary[f"{col}_mean"] = float(np.mean(finite)) if finite.size else float("nan")
        summary[f"{col}_std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        summary[f"{col}_per_fold"] = [float(v) for v in values]
    save_json(summary, os.path.join(out_dir, "spatial_cv_summary.json"))

    print("-" * 78)
    print(f"Mean spatial ROC-AUC = {summary['roc_auc_mean']:.4f} "
          f"+/- {summary['roc_auc_std']:.4f}")
    print(f"Artifacts written to: {out_dir}")
    return {"summary": summary, "metrics": metrics_df, "out_dir": out_dir}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Spatial (KMeans-block) cross-validation for a transformer.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model", choices=["vit", "tabtransformer"], required=True)
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=du.RANDOM_STATE)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--scheme", choices=["kmeans", "grid"], default="kmeans",
                   help="kmeans: contiguous KMeans blocks; grid: class-balanced folds of grid cells")
    p.add_argument("--cell-size", type=float, default=5000.0,
                   help="grid cell size in projected units (metres) for --scheme grid")
    return p.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    return run(args.model, n_blocks=args.blocks, epochs=args.epochs,
               batch_size=args.batch_size, learning_rate=args.learning_rate,
               patience=args.patience, seed=args.seed,
               augment=not args.no_augment, out_dir=args.out,
               scheme=args.scheme, cell_size=args.cell_size)


if __name__ == "__main__":
    main()
