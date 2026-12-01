# -*- coding: utf-8 -*-
"""
xai_importance.py - model-agnostic feature importance (permutation + SHAP).

Per the project protocol the importance is computed on the **training** split
by default (``--split train``); the held-out test split is available with
``--split test`` for reference only.  Both methods are perturbation-based and
therefore answer "how much does this feature change the prediction?", unlike
attention weights which only describe token routing.

Because the model consumes the encoded/scaled features, permutation importance
is reported per transformed column and, for the original features, from a
grouped shuffle that moves all one-hot columns of a categorical factor together
(so every permuted row is still a valid category).  SHAP values are summed over
the one-hot columns of their parent feature.

Usage
-----
    python -m ffsm.xai.xai_importance --model vit
    python -m ffsm.xai.xai_importance --model tabtransformer --split train --no-shap

Outputs (under ``results/<model>/xai/importance/``)
-----------------------------------------------------
feature_importance_transformed.csv   per encoded column
feature_importance_raw.csv           aggregated per original feature
importance_info.json
"""

from __future__ import annotations

import argparse
import os
import warnings
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ffsm.utils import ensure_dir, save_json
from ffsm.xai.xai_common import load_context, probability_fn


# ----------------------------------------------------------------------------
# raw-feature mapping
# ----------------------------------------------------------------------------

def map_transformed_to_raw(feature_names: Sequence[str],
                           raw_features: Sequence[str]) -> List[str]:
    """Map each encoded column to its original feature name."""
    mapping: List[str] = []
    for name in feature_names:
        body = name.split("__", 1)[1] if "__" in name else name
        match = None
        for raw in sorted(raw_features, key=len, reverse=True):
            if body == raw or body.startswith(raw + "_"):
                match = raw
                break
        mapping.append(match if match is not None else body)
    return mapping


# ----------------------------------------------------------------------------
# permutation importance
# ----------------------------------------------------------------------------

def permutation_importance(predict_fn, X, y, feature_names, n_repeats=15,
                           seed=42) -> pd.DataFrame:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).ravel().astype(int)
    base = roc_auc_score(y, predict_fn(X)) if len(np.unique(y)) > 1 else float("nan")
    rng = np.random.default_rng(seed)

    deltas = np.zeros((n_repeats, X.shape[1]), dtype=np.float64)
    for r in range(n_repeats):
        for j in range(X.shape[1]):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            Xp_auc = roc_auc_score(y, predict_fn(Xp)) if len(np.unique(y)) > 1 else np.nan
            deltas[r, j] = base - Xp_auc

    df = pd.DataFrame({
        "feature": list(feature_names),
        "perm_importance_mean": np.nanmean(deltas, axis=0),
        "perm_importance_std": np.nanstd(deltas, axis=0, ddof=1),
    })
    df["base_roc_auc"] = base
    df["perm_rank"] = df["perm_importance_mean"].rank(ascending=False,
                                                       method="min").astype(int)
    return df.sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)


def grouped_permutation_importance(predict_fn, X, y, mapping, n_repeats=15,
                                   seed=42) -> pd.DataFrame:
    """Permutation importance per original feature.

    All encoded columns of a feature (the one-hot indicators of a categorical
    factor) are shuffled together with one row permutation, so each point
    receives another point's complete category assignment.  Shuffling the
    indicators independently would create impossible codings (e.g. two classes
    at once), and the sum of those column drops does not measure the factor.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).ravel().astype(int)
    base = roc_auc_score(y, predict_fn(X))
    rng = np.random.default_rng(seed)
    groups = list(dict.fromkeys(mapping))
    cols = {g: [j for j, m in enumerate(mapping) if m == g] for g in groups}

    deltas = np.zeros((n_repeats, len(groups)), dtype=np.float64)
    for r in range(n_repeats):
        for k, g in enumerate(groups):
            Xp = X.copy()
            Xp[:, cols[g]] = Xp[rng.permutation(len(X))][:, cols[g]]
            deltas[r, k] = base - roc_auc_score(y, predict_fn(Xp))

    df = pd.DataFrame({
        "feature": groups,
        "n_columns": [len(cols[g]) for g in groups],
        "perm_importance_mean": deltas.mean(axis=0),
        "perm_importance_std": deltas.std(axis=0, ddof=1),
    })
    df["base_roc_auc"] = base
    df["perm_rank"] = df["perm_importance_mean"].rank(ascending=False,
                                                       method="min").astype(int)
    return df.sort_values("perm_importance_mean", ascending=False).reset_index(drop=True)


def aggregate_to_raw(df: pd.DataFrame, mapping: Sequence[str],
                     value_cols: Sequence[str]) -> pd.DataFrame:
    tmp = df.copy()
    tmp["_raw"] = list(mapping)
    agg = {c: "sum" for c in value_cols if c in tmp.columns}
    if "perm_importance_std" in tmp.columns:
        agg["perm_importance_std"] = "sum"      # conservative upper bound
    out = tmp.groupby("_raw", as_index=False).agg(agg)
    out = out.rename(columns={"_raw": "feature"})
    # ranks from the aggregated means
    for col, rank_col in (("perm_importance_mean", "perm_rank"),
                          ("shap_mean_abs", "shap_rank")):
        if col in out.columns:
            out[rank_col] = out[col].rank(ascending=False, method="min").astype(int)
    sort_col = "perm_importance_mean" if "perm_importance_mean" in out.columns \
        else ("shap_mean_abs" if "shap_mean_abs" in out.columns else "feature")
    ascending = sort_col == "feature"
    return out.sort_values(sort_col, ascending=ascending).reset_index(drop=True)


# ----------------------------------------------------------------------------
# SHAP
# ----------------------------------------------------------------------------

def compute_shap(predict_fn, X_background, X_eval, feature_names,
                 n_background=20, nsamples=1024, seed=42):
    try:
        import shap
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"shap unavailable, skipping SHAP: {exc}")
        return None

    np.random.seed(seed)
    background = shap.kmeans(np.asarray(X_background, dtype=np.float32), n_background)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.KernelExplainer(predict_fn, background)
        values = explainer.shap_values(np.asarray(X_eval, dtype=np.float32),
                                       nsamples=nsamples, silent=True)
    if isinstance(values, (list, tuple)):
        values = values[-1]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.shape[0] != X_eval.shape[0] and values.T.shape[0] == X_eval.shape[0]:
        values = values.T
    return values


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def run(model_name: str, artifacts_dir: str = None, split: str = "train",
        n_repeats: int = 15, run_shap: bool = True, shap_eval: int = 100,
        shake_background: int = 20, nsamples: int = 1024) -> Dict[str, Any]:
    ctx = load_context(model_name, artifacts_dir)
    out_dir = ensure_dir(os.path.join(ctx.xai_dir("importance")))

    X = ctx.X_train if split == "train" else ctx.X_test
    y = ctx.y_train if split == "train" else ctx.y_test
    predict_fn = probability_fn(ctx)

    # ---- permutation importance -----------------------------------------
    perm = permutation_importance(predict_fn, X, y, ctx.feature_names,
                                  n_repeats=n_repeats, seed=ctx.seed)
    mapping = map_transformed_to_raw(ctx.feature_names, ctx.raw_features)
    grouped = grouped_permutation_importance(predict_fn, X, y, mapping,
                                             n_repeats=n_repeats, seed=ctx.seed)

    # ---- SHAP ------------------------------------------------------------
    shap_df = None
    shap_values = None
    if run_shap:
        n_eval = min(shap_eval, len(X))
        shap_values = compute_shap(predict_fn, X, X[:n_eval], ctx.feature_names,
                                   n_background=shake_background,
                                   nsamples=nsamples, seed=ctx.seed)
        if shap_values is not None:
            mean_abs = np.abs(shap_values).mean(axis=0)
            shap_df = pd.DataFrame({"feature": list(ctx.feature_names),
                                    "shap_mean_abs": mean_abs})

    # ---- merge transformed + aggregate to raw ----------------------------
    merged = perm.copy()
    if shap_df is not None:
        merged = merged.merge(shap_df, on="feature", how="left")
    # perm is sorted by importance, so map by name rather than by position
    raw_of = dict(zip(ctx.feature_names, mapping))
    merged["raw_feature"] = merged["feature"].map(raw_of)
    transformed_path = os.path.join(out_dir, "feature_importance_transformed.csv")
    merged.to_csv(transformed_path, index=False)

    # factor level: permutation from the grouped shuffle, SHAP summed over columns
    raw_df = grouped.drop(columns="base_roc_auc")
    if shap_df is not None:
        shap_raw = aggregate_to_raw(merged, merged["raw_feature"], ["shap_mean_abs"])
        raw_df = raw_df.merge(shap_raw[["feature", "shap_mean_abs", "shap_rank"]],
                              on="feature", how="left")
    raw_df.to_csv(os.path.join(out_dir, "feature_importance_raw.csv"), index=False)

    spearman = float("nan")
    if shap_df is not None:
        both = raw_df.dropna(subset=["perm_rank", "shap_rank"])
        if len(both) > 2:
            spearman = float(pd.Series(both["perm_rank"]).corr(
                pd.Series(both["shap_rank"]), method="spearman"))

    info = dict(model=model_name, split=split, importance_split=split,
                n_eval=int(len(X)), n_repeats=int(n_repeats),
                shap_available=shap_values is not None,
                rank_spearman=spearman,
                base_roc_auc=float(perm["base_roc_auc"].iloc[0]),
                note="Importance is perturbation-based; attention is NOT used.")
    save_json(info, os.path.join(out_dir, "importance_info.json"))
    print(f"Top raw features by permutation importance ({split}):")
    for _, r in raw_df.sort_values("perm_importance_mean", ascending=False).head(5).iterrows():
        print(f"  {r['feature']:<20s} {r['perm_importance_mean']:.5f}")
    print(f"Artifacts written to: {out_dir}")
    return {"raw": raw_df, "transformed": merged, "info": info, "out_dir": out_dir}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Permutation + SHAP feature importance.")
    p.add_argument("--model", choices=["vit", "tabtransformer"], required=True)
    p.add_argument("--artifacts", type=str, default=None)
    p.add_argument("--split", choices=["train", "test"], default="train",
                   help="data used for importance (default train, per protocol)")
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--shap-eval", type=int, default=100)
    p.add_argument("--shap-background", type=int, default=20)
    p.add_argument("--shap-samples", type=int, default=1024)
    return p.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    return run(args.model, args.artifacts, args.split, args.repeats,
               run_shap=not args.no_shap, shap_eval=args.shap_eval,
               shake_background=args.shap_background, nsamples=args.shap_samples)


if __name__ == "__main__":
    main()
