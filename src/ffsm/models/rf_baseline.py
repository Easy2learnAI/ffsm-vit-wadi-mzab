# -*- coding: utf-8 -*-
"""
rf_baseline.py - simple Random Forest baseline for tabular flood
susceptibility, trained with exactly the same leak-free protocol as
``vit_opt.py`` and ``tabtransformer.py``.

Protocol (identical to the two transformer models)
--------------------------------------------------
1. ``features.csv`` is loaded (raw factors, not pre-encoded).
2. The dataset is split into train/test using the SAME fixed split
   (``data/splits/train_fixed.csv`` + ``data/splits/test_fixed.csv``) that the
   other models use, so every model is compared on identical rows.
3. One-hot encoding and min-max scaling are fitted on the training split only
   and applied to the test split.
4. The random forest is trained on the full training split and evaluated once
   on the held-out test set.

Usage::

    python -m ffsm.models.rf_baseline                       # use the fixed split (default)
    python -m ffsm.models.rf_baseline --no-fixed-split      # fresh stratified random split
    python -m ffsm.models.rf_baseline --n-estimators 300 --max-depth 8 --out results/rf_other

Outputs (under ``--out``)
-------------------------
config.json, preprocessor.joblib, model.joblib, metrics.json,
predictions_test.csv
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict

import numpy as np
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
DEFAULT_OUT = os.path.join(ARTIFACTS_ROOT, "rf_baseline")


@dataclass
class RFConfig:
    """Everything needed to reproduce a run, in one place."""
    n_estimators: int = 200          # value used in the article
    max_depth: int = 10
    min_samples_split: int = 5
    min_samples_leaf: int = 2
    class_weight: str = "balanced"
    test_size: float = 0.30
    use_fixed_split: bool = True
    seed: int = du.RANDOM_STATE
    out_dir: str = DEFAULT_OUT


def train(cfg: RFConfig) -> Dict[str, Any]:
    """Run the full training/evaluation/persistence pipeline."""
    out_dir = ensure_dir(cfg.out_dir)
    set_global_seed(cfg.seed)

    print("=" * 78)
    print("Random Forest baseline - training")
    print("=" * 78)

    df = du.load_original()
    feature_cols = du.raw_feature_columns(df)

    if cfg.use_fixed_split:
        train_df, test_df, _, _ = du.fixed_split(df)
    else:
        train_df, test_df, _, _ = du.random_split(
            df, test_size=cfg.test_size, seed=cfg.seed)

    # ---- fit preprocessing on the training split only --------------------
    pre = du.fit_preprocessor(train_df, feature_cols)
    X_train, feature_names = du.transform_features(pre, train_df, feature_cols)
    X_test, _ = du.transform_features(pre, test_df, feature_cols)
    y_train = train_df[du.TARGET_COLUMN].to_numpy().astype(int)
    y_test = test_df[du.TARGET_COLUMN].to_numpy().astype(int)

    print(f"Transformed features ({X_train.shape[1]}): {feature_names}")
    print(f"Split sizes -> train {len(y_train)} | test {len(y_test)}")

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
    metrics = binary_classification_metrics(y_test, y_prob, threshold=0.5)
    metrics["roc_auc_sk"] = (
        float(roc_auc_score(y_test, y_prob))
        if len(np.unique(y_test)) > 1 else float("nan"))
    metrics.update(model="rf_baseline",
                   split=("fixed" if cfg.use_fixed_split else "random"),
                   n_features=int(X_train.shape[1]), n_train=int(len(y_train)),
                   n_test=int(len(y_test)), timestamp=utc_timestamp())

    print(f"\nHeld-out test ROC-AUC: {metrics['roc_auc']:.4f} | "
          f"accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

    import joblib

    joblib.dump(pre, os.path.join(out_dir, "preprocessor.joblib"))
    joblib.dump(clf, os.path.join(out_dir, "model.joblib"))
    save_json(asdict(cfg), os.path.join(out_dir, "train_config.json"))
    save_json({
        "model_name": "rf_baseline",
        "family": "random_forest",
        "input_kind": "flat",
        "outputs_logits": False,
        "feature_names": feature_names,
        "raw_features": feature_cols,
        "target": du.TARGET_COLUMN,
        "params": {"n_estimators": cfg.n_estimators, "max_depth": cfg.max_depth,
                   "min_samples_split": cfg.min_samples_split,
                   "min_samples_leaf": cfg.min_samples_leaf,
                   "class_weight": cfg.class_weight},
        "n_features": int(X_train.shape[1]),
        "seed": cfg.seed,
        "test_size": cfg.test_size,
    }, os.path.join(out_dir, "config.json"))
    save_json(metrics, os.path.join(out_dir, "metrics.json"))
    save_predictions_csv(y_test, y_prob, os.path.join(out_dir, "predictions_test.csv"))

    print(f"\nArtifacts written to: {out_dir}")
    return {"model": clf, "metrics": metrics, "out_dir": out_dir}


# =============================================================================
# CLI
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the standalone Random Forest baseline on features.csv.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--n-estimators", type=int, default=RFConfig.n_estimators)
    p.add_argument("--max-depth", type=int, default=RFConfig.max_depth)
    p.add_argument("--min-samples-split", type=int, default=RFConfig.min_samples_split)
    p.add_argument("--min-samples-leaf", type=int, default=RFConfig.min_samples_leaf)
    p.add_argument("--class-weight", type=str, default=RFConfig.class_weight)
    p.add_argument("--test-size", type=float, default=RFConfig.test_size)
    p.add_argument("--use-fixed-split", action="store_true",
                   default=RFConfig.use_fixed_split,
                   help="use data/splits/train_fixed.csv + test_fixed.csv")
    p.add_argument("--no-fixed-split", dest="use_fixed_split",
                   action="store_false",
                   help="use a fresh stratified random split instead")
    p.add_argument("--seed", type=int, default=RFConfig.seed)
    p.add_argument("--out", type=str, default=DEFAULT_OUT)
    return p.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = RFConfig(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        class_weight=args.class_weight, test_size=args.test_size,
        use_fixed_split=args.use_fixed_split, seed=args.seed, out_dir=args.out,
    )
    return train(cfg)


if __name__ == "__main__":
    main()
