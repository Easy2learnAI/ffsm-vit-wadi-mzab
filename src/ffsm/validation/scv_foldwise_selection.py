# -*- coding: utf-8 -*-
"""
scv_foldwise_selection.py - repeat the factor screening inside every spatial-CV fold,
using that fold's training data only, and retrain the folds whose selected factor set
differs from the global one.

The screening rule is the global one (Spearman |r_s| >= 0.70; within a
flagged pair the factor with the lower IGR is excluded unless both have IGR > 0.05),
implemented in screening_by_partition.screen().  SPI and TRI stay removed (earlier
pre-screen).

For every fold whose selection differs, all three models are trained twice on the
same fold with identical seeds: once with the global factor set (baseline rerun,
which also checks that the stored predictions are reproduced) and once with the
fold-wise set.  Folds whose selection does not differ keep their stored predictions,
because their inputs, seeds and preprocessing are unchanged.

Usage
-----
    python -m ffsm.validation.scv_foldwise_selection                 # KMeans and grid designs
    python -m ffsm.validation.scv_foldwise_selection --scheme kmeans

Needs the stored sector and grid SCV runs (results/{vit,tabtransformer,rf}_spatial_cv[_grid]).

Outputs (results/foldwise_selection/)
-------------------------------------
fold_screening.csv        excluded factors and IGR per fold and design
fold_metrics.csv          per-fold metrics: stored, baseline rerun, fold-wise selection
summary.csv               fold-mean and pooled out-of-fold metrics per variant
runs/<scheme>/<model>_<variant>/folds/fold_XX/...   retrained fold artifacts
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ffsm import data_utils as du
from ffsm import paths
from ffsm.preprocessing import screening_by_partition as sp
from ffsm.utils import ensure_dir
from ffsm.validation import rf_spatial_cv as rfcv
from ffsm.validation import spatial_cv as scv

OUT = paths.results("foldwise_selection")
MODELS = [("ViT", "vit"), ("FTT", "tabtransformer"), ("RF", "rf")]
STORED = {"kmeans": "{key}_spatial_cv", "grid": "{key}_spatial_cv_grid"}


def fold_labels(df, scheme):
    xy = df[du.COORDINATE_COLUMNS].to_numpy()
    if scheme == "grid":
        return du.assign_grid_folds(xy, df[du.TARGET_COLUMN].to_numpy(), 5, 5000.0, du.RANDOM_STATE)
    return du.assign_spatial_blocks(xy, 5, du.RANDOM_STATE)


def train_fold(key, train_df, test_df, feature_cols, fold, out_dir):
    if key == "rf":
        cfg = rfcv.RFCVConfig(n_estimators=200, out_dir=out_dir)
        rfcv.run_fold_rf(train_df, test_df, feature_cols, fold, out_dir, cfg)
    else:
        scv.run_fold(scv.get_adapter(key), train_df, test_df, feature_cols, fold, out_dir,
                     epochs=100, batch_size=32, learning_rate=1e-3, patience=15,
                     seed=du.RANDOM_STATE, augment=True)
    return pd.read_csv(os.path.join(out_dir, "folds", f"fold_{fold:02d}", "predictions_test.csv"))


def fold_metrics(p):
    pos, neg = p[p.y_true == 1], p[p.y_true == 0]
    two_class = len(pos) > 0 and len(neg) > 0
    return {"n": len(p), "n_flood": len(pos),
            "auc": roc_auc_score(p.y_true, p.y_prob) if two_class else np.nan,
            "acc": (p.y_pred == p.y_true).mean(),
            "sens": (pos.y_pred == 1).mean() if len(pos) else np.nan,
            "spec": (neg.y_pred == 0).mean() if len(neg) else np.nan}


def run(schemes):
    ensure_dir(OUT)
    df = du.load_original()
    global_cols = du.raw_feature_columns(df)
    screen_rows, metric_rows, summary_rows = [], [], []

    for scheme in schemes:
        labels = fold_labels(df, scheme)
        selected = {}
        for k in range(5):
            train_df = df.loc[labels != k].reset_index(drop=True)
            igr, _, excluded, flagged, _ = sp.screen(train_df)
            cols = [c for c in global_cols if c not in excluded]
            selected[k] = cols
            screen_rows.append({"scheme": scheme, "fold": k, "n_train": len(train_df),
                                "excluded": ";".join(excluded), "flagged": ";".join(flagged),
                                "differs_from_global": cols != global_cols,
                                **{f"igr_{c}": round(v, 4) for c, v in igr.items()}})
            print(f"[{scheme} fold {k}] n_train={len(train_df)} excluded={excluded}")

        for name, key in MODELS:
            stored_dir = paths.results(STORED[scheme].format(key=key))
            preds = {"stored": {}, "baseline_rerun": {}, "foldwise": {}}
            for k in range(5):
                stored = pd.read_csv(os.path.join(stored_dir, "folds", f"fold_{k:02d}", "predictions_test.csv"))
                preds["stored"][k] = stored
                if selected[k] == global_cols:
                    preds["baseline_rerun"][k] = stored
                    preds["foldwise"][k] = stored
                    continue
                train_df = df.loc[labels != k].reset_index(drop=True)
                test_df = df.loc[labels == k].reset_index(drop=True)
                for variant, cols in (("baseline_rerun", global_cols), ("foldwise", selected[k])):
                    run_dir = os.path.join(OUT, "runs", scheme, f"{key}_{variant}")
                    print(f"[{scheme} fold {k}] training {name} ({variant}, {len(cols)} factors)")
                    preds[variant][k] = train_fold(key, train_df, test_df, cols, k, run_dir)
                for variant in preds:
                    metric_rows.append({"scheme": scheme, "model": name, "fold": k, "variant": variant,
                                        "n_factors": len(selected[k] if variant == "foldwise" else global_cols),
                                        **fold_metrics(preds[variant][k])})
                rerun, stored_p = preds["baseline_rerun"][k].y_prob.to_numpy(), stored.y_prob.to_numpy()
                print(f"    max |stored - rerun| prob = {np.abs(rerun - stored_p).max():.2e}")

            for variant, by_fold in preds.items():
                per = [fold_metrics(by_fold[k]) for k in range(5)]
                aucs = np.array([m["auc"] for m in per], dtype=float)
                allp = pd.concat([by_fold[k] for k in range(5)])
                pooled = fold_metrics(allp)
                summary_rows.append({"scheme": scheme, "model": name, "variant": variant,
                                     "fold_mean_auc": np.nanmean(aucs),
                                     "fold_sd_auc": np.nanstd(aucs, ddof=1),
                                     "pooled_auc": pooled["auc"], "pooled_acc": pooled["acc"],
                                     "pooled_sens": pooled["sens"], "pooled_spec": pooled["spec"],
                                     "n_correct": int((allp.y_pred == allp.y_true).sum())})

    pd.DataFrame(screen_rows).to_csv(os.path.join(OUT, "fold_screening.csv"), index=False)
    pd.DataFrame(metric_rows).to_csv(os.path.join(OUT, "fold_metrics.csv"), index=False)
    summary = pd.DataFrame(summary_rows)
    for col in ("fold_mean_auc", "pooled_auc", "pooled_acc"):
        summary[f"rank_{col}"] = summary.groupby(["scheme", "variant"])[col].rank(ascending=False, method="min")
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(pd.DataFrame(metric_rows).round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description="Fold-wise factor screening for spatial CV.")
    p.add_argument("--scheme", choices=["kmeans", "grid", "both"], default="both")
    args = p.parse_args(argv)
    run(["kmeans", "grid"] if args.scheme == "both" else [args.scheme])


if __name__ == "__main__":
    main()
