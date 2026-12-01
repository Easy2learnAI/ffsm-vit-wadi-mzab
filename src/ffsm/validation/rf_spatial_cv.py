# -*- coding: utf-8 -*-
"""
rf_spatial_cv.py - spatial cross-validation for Random Forest, using the same
KMeans spatial blocks as vit_spatial_cv and tabtransformer_spatial_cv.

Protocol (identical to spatial_cv.py)
-------------------------------------
- Load original features.csv + coordinates.
- Partition into n_blocks spatial blocks with KMeans on long/lat.
- Leave-one-block-out: for each fold, hold out 1 block as test, use remaining
  4 blocks for train/val. Here we train RF on all 4 blocks (no val split needed)
  after fitting preprocessing on those 4 blocks only.
- Save outputs in the same format: folds/, spatial_cv_metrics.csv,
  spatial_cv_summary.json.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from ffsm import data_utils as du
from ffsm import paths
from ffsm.utils import (
    binary_classification_metrics,
    ensure_dir,
    save_json,
    save_predictions_csv,
    set_global_seed,
    utc_timestamp,
)

ARTIFACTS_ROOT = paths.RESULTS_DIR                # every run writes to results/<run>
DEFAULT_OUT = os.path.join(ARTIFACTS_ROOT, "rf_spatial_cv")


@dataclass
class RFCVConfig:
    n_blocks: int = 5
    seed: int = du.RANDOM_STATE
    n_estimators: int = 200          # value used in the article
    max_depth: int = 10
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    class_weight: str = "balanced"
    out_dir: str = DEFAULT_OUT


def run_fold_rf(train_df: pd.DataFrame, test_df: pd.DataFrame,
                feature_cols: List[str], block: int, out_dir: str,
                cfg: RFCVConfig) -> Dict[str, Any]:
    fold_dir = ensure_dir(os.path.join(out_dir, "folds", f"fold_{block:02d}"))

    # Fit preprocessing on this fold's training blocks only
    pre = du.fit_preprocessor(train_df, feature_cols)
    X_train, feature_names = du.transform_features(pre, train_df, feature_cols)
    X_test, _ = du.transform_features(pre, test_df, feature_cols)
    y_train = train_df[du.TARGET_COLUMN].to_numpy().astype(int)
    y_test = test_df[du.TARGET_COLUMN].to_numpy().astype(int)

    set_global_seed(cfg.seed)
    clf = RandomForestClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_split=cfg.min_samples_split,
        min_samples_leaf=cfg.min_samples_leaf,
        class_weight=cfg.class_weight,
        random_state=cfg.seed,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_true_arr = y_test.astype(int)
    metrics = binary_classification_metrics(y_true_arr, y_prob)
    if len(np.unique(y_true_arr)) > 1:
        try:
            metrics["roc_auc_sk"] = float(roc_auc_score(y_true_arr, y_prob))
        except Exception:
            metrics["roc_auc_sk"] = float("nan")
    else:
        metrics["roc_auc_sk"] = float("nan")

    metrics.update(
        block=block,
        n_train=int(len(y_train)),
        n_val=0,
        n_test=int(len(y_test)),
        n_features=int(X_train.shape[1]),
        n_positive_test=int(y_true_arr.sum()),
        test_minority=int(min(y_true_arr.sum(), (1 - y_true_arr).sum())),
    )

    # Save artifacts (sklearn model with joblib)
    import joblib

    joblib.dump(pre, os.path.join(fold_dir, "preprocessor.joblib"))
    joblib.dump(clf, os.path.join(fold_dir, "model.joblib"))
    save_json(metrics, os.path.join(fold_dir, "metrics.json"))
    save_json({
        "feature_names": feature_names,
        "block": block,
        "n_features": int(X_train.shape[1]),
        "model": "rf",
    }, os.path.join(fold_dir, "config.json"))
    save_predictions_csv(y_true_arr, y_prob,
                         os.path.join(fold_dir, "predictions_test.csv"),
                         extra={"long": test_df["long"], "lat": test_df["lat"]}
                         if du.has_coordinates(test_df) else None)

    return metrics


def main(argv=None) -> Dict[str, Any]:
    p = argparse.ArgumentParser(description="Spatial CV for Random Forest")
    p.add_argument("--blocks", type=int, default=5)
    p.add_argument("--seed", type=int, default=du.RANDOM_STATE)
    p.add_argument("--n-estimators", type=int, default=RFCVConfig.n_estimators)
    p.add_argument("--max-depth", type=int, default=10)
    p.add_argument("--min-samples-split", type=int, default=5)
    p.add_argument("--min-samples-leaf", type=int, default=2)
    p.add_argument("--class-weight", type=str, default="balanced")
    p.add_argument("--out", type=str, default=DEFAULT_OUT)
    p.add_argument("--scheme", choices=["kmeans", "grid"], default="kmeans",
                   help="kmeans: contiguous KMeans blocks; grid: class-balanced folds of grid cells")
    p.add_argument("--cell-size", type=float, default=5000.0,
                   help="grid cell size in projected units (metres) for --scheme grid")
    args = p.parse_args(argv)

    cfg = RFCVConfig(
        n_blocks=args.blocks, seed=args.seed,
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        class_weight=args.class_weight, out_dir=args.out,
    )

    out_dir = ensure_dir(cfg.out_dir)
    set_global_seed(cfg.seed)

    df = du.load_original()
    feature_cols = du.raw_feature_columns(df)

    # Build spatial blocks
    if not du.has_coordinates(df):
        raise ValueError("Spatial CV requires long/lat")
    if args.scheme == "grid":
        labels = du.assign_grid_folds(df[du.COORDINATE_COLUMNS].to_numpy(),
                                      df[du.TARGET_COLUMN].to_numpy(),
                                      cfg.n_blocks, args.cell_size, cfg.seed)
    else:
        labels = du.assign_spatial_blocks(df[du.COORDINATE_COLUMNS].to_numpy(),
                                         n_blocks=cfg.n_blocks, seed=cfg.seed)

    fold_metrics: List[Dict[str, Any]] = []
    for block in range(cfg.n_blocks):
        test_mask = labels == block
        if test_mask.sum() == 0 or (~test_mask).sum() == 0:
            continue
        train_df_b = df.loc[~test_mask].reset_index(drop=True)
        test_df_b = df.loc[test_mask].reset_index(drop=True)
        m = run_fold_rf(train_df_b, test_df_b, feature_cols, block,
                        out_dir, cfg)
        fold_metrics.append(m)

    metrics_df = pd.DataFrame(fold_metrics)
    metrics_df.to_csv(os.path.join(out_dir, "spatial_cv_metrics.csv"), index=False)

    def mean_std(col: str) -> tuple:
        s = metrics_df[col]
        s = s[np.isfinite(s)]
        if len(s) == 0:
            return float("nan"), float("nan")
        return float(s.mean()), float(s.std(ddof=0) if len(s) > 1 else 0.0)

    summary = {
        "model": "rf",
        "n_blocks": cfg.n_blocks,
        "scheme": args.scheme,
        "cell_size": float(args.cell_size) if args.scheme == "grid" else None,
        "n_folds": int(len(metrics_df)),
        "seed": cfg.seed,
        "timestamp": utc_timestamp(),
    }
    for c in ["roc_auc", "accuracy", "precision", "recall", "f1"]:
        m, sd = mean_std(c)
        summary[f"{c}_mean"] = m
        summary[f"{c}_std"] = sd
        summary[f"{c}_per_fold"] = [float(x) if np.isfinite(x) else None for x in metrics_df[c].tolist()]

    save_json(summary, os.path.join(out_dir, "spatial_cv_summary.json"))
    print("RF spatial CV done")
    print(f"ROC-AUC mean±std: {summary['roc_auc_mean']:.4f}±{summary['roc_auc_std']:.4f}")
    return {"out_dir": out_dir, "summary": summary, "metrics_df": metrics_df}


if __name__ == "__main__":
    main()
