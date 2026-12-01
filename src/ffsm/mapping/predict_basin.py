# -*- coding: utf-8 -*-
"""
predict_basin.py - basin-wide flash flood susceptibility scores.

Applies the three models trained on the fixed split (Random Forest, Vision
Transformer and Feature-Token Transformer / TabTransformer) to the cells of the
Wadi M'Zab basin grid (``data/external/All_Datapoints.csv``) and assigns every
score to one of five susceptibility classes with fixed intervals:

    0  Very Low   S < 0.15
    1  Low        0.15 <= S < 0.35
    2  Moderate   0.35 <= S < 0.65
    3  High       0.65 <= S < 0.85
    4  Very High  S >= 0.85

The scores are relative susceptibility scores, not calibrated probabilities.
The article uses ``--stride 4`` (every fourth valid cell in row order,
501,818 cells).

Outputs (in ``results/``)
-------------------------
basin_predictions_stride<k>.npz   scores of the three models (keys ``rf``,
                                  ``vit``, ``tab``) and the cell coordinates
                                  ``X``, ``Y``; re-used by
                                  ``ffsm.evaluation.audit_runs`` (zonation shares)
basin_susceptibility_stride<k>.csv  X, Y (UTM 31N, EPSG:32631), score and class
                                  of each model, ready to load in a GIS

Needs the trained runs ``results/{rf_baseline,vit_opt,tabtransformer}``::

    python -m ffsm.mapping.predict_basin --stride 4
"""

import argparse
import os
import time

import joblib
import numpy as np
import pandas as pd

from ffsm import paths
from ffsm.models import tabtransformer, vit_opt

FEATURE_COLUMNS = ['TPI', 'lithology_raster', 'STI', 'TWI1', 'LULC1', 'Slope1',
                   'HillShade1', 'Hdistance1', 'Curvature1', 'Aspect1', 'NDVI0',
                   'rainfall1', 'DEM']
CLASS_BOUNDS = [0.15, 0.35, 0.65, 0.85]
CLASS_NAMES = ["Very Low", "Low", "Moderate", "High", "Very High"]
MODELS = [("vit", "Vision Transformer"), ("tab", "TabTransformer (FTT)"), ("rf", "Random Forest")]


def classify_scores(scores: np.ndarray) -> np.ndarray:
    """Susceptibility class (0-4) of each score, with the fixed intervals above."""
    return np.digitize(scores, CLASS_BOUNDS).astype(np.uint8)


def load_basin_grid(path: str, stride: int) -> pd.DataFrame:
    """Basin cells with complete factors, sub-sampled every ``stride`` rows."""
    df = pd.read_csv(path)
    if 'lithology_' in df.columns:            # name truncated by the shapefile export
        df = df.rename(columns={'lithology_': 'lithology_raster'})
    n_raw = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS + ['X', 'Y']).reset_index(drop=True)
    print(f"Loaded {n_raw:,} cells, {len(df):,} with complete factors.")
    if stride > 1:
        df = df.iloc[::stride].reset_index(drop=True)
    print(f"Using {len(df):,} cells (stride {stride}).")
    return df


def predict_all(df: pd.DataFrame) -> dict:
    """Scores of the three models; preprocessing fitted on the training split."""
    import tensorflow as tf

    pre = joblib.load(paths.results("rf_baseline", "preprocessor.joblib"))
    X = pre.transform(df[FEATURE_COLUMNS]).astype(np.float32)
    n_features = X.shape[1]
    print(f"Feature matrix: {X.shape}")

    t0 = time.time()
    rf = joblib.load(paths.results("rf_baseline", "model.joblib"))
    p_rf = rf.predict_proba(X)[:, 1]
    print(f"Random Forest done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    vit = vit_opt.build_model(n_features)
    vit.load_weights(paths.results("vit_opt", "best_model.weights.h5"))
    logits = vit.predict(X.reshape(-1, n_features, 1), batch_size=4096, verbose=1)
    p_vit = tf.sigmoid(logits).numpy().ravel()
    print(f"Vision Transformer done ({time.time() - t0:.1f}s)")

    t0 = time.time()
    tab = tabtransformer.build_model(n_features)
    tab.load_weights(paths.results("tabtransformer", "best_model.weights.h5"))
    p_tab = tab.predict(X, batch_size=4096, verbose=1).ravel()
    print(f"TabTransformer done ({time.time() - t0:.1f}s)")

    return {"rf": p_rf, "vit": p_vit, "tab": p_tab}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Predict susceptibility scores over the basin grid.")
    p.add_argument("--datapoints", type=str, default=paths.BASIN_DATAPOINTS_CSV,
                   help="basin grid with the factor columns plus X, Y")
    p.add_argument("--stride", type=int, default=4,
                   help="keep every k-th valid cell (4 in the article; 1 = all cells)")
    p.add_argument("--cache", type=str, default=None,
                   help="prediction cache (default results/basin_predictions_stride<k>.npz); "
                        "delete it to force new predictions")
    args = p.parse_args(argv)

    paths.ensure(paths.RESULTS_DIR)
    df = load_basin_grid(args.datapoints, args.stride)

    cache = args.cache or paths.results(f"basin_predictions_stride{args.stride}.npz")
    if os.path.exists(cache):
        print(f"Loading cached predictions from {cache}")
        z = np.load(cache)
        scores = {k: z[k] for k, _ in MODELS}
        if len(scores["rf"]) != len(df):
            raise ValueError(f"{cache} has {len(scores['rf']):,} cells, the grid has {len(df):,}; "
                             "delete the cache or use the matching --stride.")
    else:
        scores = predict_all(df)
        np.savez_compressed(cache, X=df['X'].to_numpy(), Y=df['Y'].to_numpy(), **scores)
        print(f"Predictions saved to {cache}")

    table = pd.DataFrame({"X": df['X'].round(2), "Y": df['Y'].round(2)})
    print(f"\n{'Class':<12}" + "".join(f"{name:>24}" for _, name in MODELS))
    shares = {}
    for key, _ in MODELS:
        cls = classify_scores(scores[key])
        table[f"score_{key}"] = np.round(scores[key], 4)
        table[f"class_{key}"] = cls
        shares[key] = np.bincount(cls, minlength=5) / len(cls) * 100
    for i, cname in enumerate(CLASS_NAMES):
        print(f"{cname:<12}" + "".join(f"{shares[k][i]:>23.2f}%" for k, _ in MODELS))

    out_csv = paths.results(f"basin_susceptibility_stride{args.stride}.csv")
    table.to_csv(out_csv, index=False)
    print(f"\nScores and classes written to {out_csv}")


if __name__ == "__main__":
    main()
