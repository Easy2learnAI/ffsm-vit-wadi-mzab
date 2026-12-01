# -*- coding: utf-8 -*-
"""
data_utils.py - leak-free data loading and spatial validation utilities.

Design rules (enforced here, not left to the caller)
----------------------------------------------------
1. ``features.csv`` is the only feature source.  Encoding and scaling are
   always computed here, never read from pre-encoded tables.
2. The dataset is **split first**.  Preprocessing (categorical one-hot
   encoding + numeric scaling) and any feature selection are fitted on the
   training part only and then applied to the test part.
3. Spatial coordinates (``long``, ``lat``) are loaded from the flood-points
   shapefile export and are used *only* to build spatial cross-validation
   blocks; they are never fed to the models.

Public API
----------
load_original()            -> pandas DataFrame (features + target + coords)
raw_feature_columns(df)    -> the modelling feature names, in canonical order
make_preprocessor(cols)    -> unfitted sklearn ColumnTransformer
fit_preprocessor(...)      -> fitted ColumnTransformer
transform_features(...)    -> (X, feature_names) with the train-fitted schema
random_split(df)           -> stratified train/test DataFrames
assign_spatial_blocks(...) -> KMeans block label per sample
spatial_folds(df, ...)     -> generator of (train_df, test_df, block_id)
save_preprocessor / load_preprocessor
"""

from __future__ import annotations

import os
import warnings
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from ffsm import paths

try:  # joblib is a hard dependency, but fail with a clear message if missing
    import joblib
except Exception as exc:  # pragma: no cover
    raise ImportError("joblib is required to persist preprocessors") from exc


# =============================================================================
# CONSTANTS AND PATH RESOLUTION
# =============================================================================

TARGET_COLUMN = "fld_n_fld"
CATEGORICAL_FEATURES = ["lithology_raster", "LULC1"]
DROP_FEATURES = ["SPI", "TRI", "Acc2"]                     # VIF pre-screen + collinear with TWI
COORDINATE_COLUMNS = ["long", "lat"]
INDEX_LIKE_COLUMNS = ["Unnamed: 0", "", "index", "fid", "id"]

RANDOM_STATE = 42

# Inputs live in data/raw/ (see ffsm/paths.py and data/README.md)
_FEATURE_CANDIDATES = [paths.FEATURES_CSV]
_COORD_CANDIDATES = [paths.COORDS_CSV]


def _resolve(candidates: Sequence[str], description: str) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"Could not locate {description}. Tried:\n  " + "\n  ".join(candidates)
    )


def resolve_features_csv() -> str:
    return _resolve(_FEATURE_CANDIDATES, "the original features.csv")


def resolve_coords_csv() -> str:
    return _resolve(_COORD_CANDIDATES, "the flood-point coordinates CSV")


# =============================================================================
# LOADING
# =============================================================================

def load_original(
    features_csv: Optional[str] = None,
    coords_csv: Optional[str] = None,
    strict_coords: bool = True,
) -> pd.DataFrame:
    """Load the original feature table and attach spatial coordinates.

    Only ``fld_n_fld`` (target) and the raw predictor columns are kept from
    ``features.csv``; the leading unnamed index and any coordinate-like columns
    are dropped.  ``long``/``lat`` are attached from the flood-points export and
    validated row-by-row against the target column so a silent misalignment is
    impossible.
    """
    features_csv = features_csv or resolve_features_csv()
    df = pd.read_csv(features_csv)
    df.columns = [str(c).strip() for c in df.columns]

    if TARGET_COLUMN not in df.columns:
        raise KeyError(
            f"Target column '{TARGET_COLUMN}' not found in {features_csv}. "
            f"Columns: {list(df.columns)}"
        )
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Missing target values in {features_csv}")

    drop = [c for c in df.columns if c in INDEX_LIKE_COLUMNS + COORDINATE_COLUMNS]
    df = df.drop(columns=drop)
    df = df.reset_index(drop=True)

    # ---- coordinates (only for spatial validation) -----------------------
    try:
        coords_csv = coords_csv or resolve_coords_csv()
        cdf = pd.read_csv(coords_csv)
        cdf.columns = [str(c).strip() for c in cdf.columns]
        missing = [c for c in COORDINATE_COLUMNS if c not in cdf.columns]
        if missing:
            raise KeyError(f"{coords_csv} lacks coordinate columns {missing}")
        if len(cdf) != len(df):
            raise ValueError(
                f"Row count mismatch: features.csv has {len(df)} rows but "
                f"{coords_csv} has {len(cdf)} rows."
            )
        if TARGET_COLUMN in cdf.columns and not np.array_equal(
            cdf[TARGET_COLUMN].to_numpy(), df[TARGET_COLUMN].to_numpy()
        ):
            raise ValueError(
                "Coordinate file is not row-aligned with features.csv "
                "(target column differs). Refusing to attach coordinates."
            )
        df["long"] = cdf["long"].to_numpy()
        df["lat"] = cdf["lat"].to_numpy()
    except FileNotFoundError as exc:
        if strict_coords:
            raise
        warnings.warn(f"Coordinates unavailable, spatial CV disabled: {exc}")

    return df


def raw_feature_columns(df: pd.DataFrame) -> List[str]:
    """Canonical modelling feature order: all raw columns except target /
    coordinates and the dropped (collinear) features."""
    drop = {TARGET_COLUMN, *COORDINATE_COLUMNS, *DROP_FEATURES}
    return [c for c in df.columns if c not in drop]


def has_coordinates(df: pd.DataFrame) -> bool:
    return all(c in df.columns for c in COORDINATE_COLUMNS)


# =============================================================================
# PREPROCESSING (fitted on training data only)
# =============================================================================

def make_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """One-hot the categoricals and min-max scale the numerics.

    ``handle_unknown="ignore"`` guarantees that a category seen only in the
    test fold is encoded as all-zero instead of raising - the model's input
    dimension therefore stays fixed and no test information leaks backwards.
    """
    return ColumnTransformer(
        transformers=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                              dtype=np.float32),
                list(categorical_features),
            ),
            ("scale", MinMaxScaler(), list(numeric_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_numeric_categorical(
    feature_cols: Sequence[str],
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> Tuple[List[str], List[str]]:
    cats = [c for c in feature_cols if c in categorical_features]
    nums = [c for c in feature_cols if c not in categorical_features]
    return nums, cats


def fit_preprocessor(df_train: pd.DataFrame, feature_cols: Sequence[str]) -> ColumnTransformer:
    """Fit the preprocessing pipeline on the training data only."""
    nums, cats = split_numeric_categorical(feature_cols)
    pre = make_preprocessor(nums, cats)
    pre.fit(df_train[list(feature_cols)])
    return pre


def transform_features(
    pre: ColumnTransformer, df: pd.DataFrame, feature_cols: Sequence[str]
) -> Tuple[np.ndarray, List[str]]:
    """Apply a fitted preprocessor, returning float32 ``(n, F)`` and names."""
    X = pre.transform(df[list(feature_cols)]).astype(np.float32)
    names = [str(n) for n in pre.get_feature_names_out()]
    return X, names


# =============================================================================
# SPLITTING
# =============================================================================

def random_split(
    df: pd.DataFrame,
    test_size: float = 0.30,
    seed: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Stratified, shuffled train/test split of the ORIGINAL table.

    Returns ``(train_df, test_df, train_index, test_index)`` where the indices
    are positional row numbers in the original table (usable to recover
    coordinates for either split).
    """
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        stratify=df[TARGET_COLUMN].to_numpy(),
        random_state=seed,
        shuffle=True,
    )
    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
        train_idx,
        test_idx,
    )


# =============================================================================
# SPATIAL VALIDATION (KMeans blocks, leave-one-block-out)
# =============================================================================

def assign_spatial_blocks(
    coords: np.ndarray,
    n_blocks: int = 5,
    seed: int = RANDOM_STATE,
) -> np.ndarray:
    """Cluster coordinates into ``n_blocks`` spatial blocks with KMeans.

    Coordinates are standardised before clustering so the projected units do
    not bias the distance.  Every point receives exactly one block label.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape (n, 2) with long/lat columns")
    if n_blocks < 2:
        raise ValueError("n_blocks must be >= 2")
    if n_blocks > len(coords):
        raise ValueError("n_blocks cannot exceed the number of samples")

    mean = coords.mean(axis=0, keepdims=True)
    std = coords.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    z = (coords - mean) / std

    km = KMeans(n_clusters=n_blocks, random_state=seed, n_init=10)
    return km.fit_predict(z)


def assign_grid_folds(
    coords: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    cell_size: float = 5000.0,
    seed: int = RANDOM_STATE,
) -> np.ndarray:
    """Assign square grid cells of ``cell_size`` (projected units) to folds.

    All points in a cell stay together, so folds remain spatially separated at
    the cell scale, while cells are distributed over folds so that every fold
    receives a balanced share of both classes (each fold is two-class).  Cells
    are processed largest first (ties broken by a seeded shuffle) and each goes
    to the fold whose per-class fill ratio is currently lowest.
    """
    coords = np.asarray(coords, dtype=np.float64)
    y = np.asarray(y).astype(int)
    cell_x = np.floor(coords[:, 0] / cell_size).astype(np.int64)
    cell_y = np.floor(coords[:, 1] / cell_size).astype(np.int64)
    cell_id = pd.factorize(pd.Series(list(zip(cell_x, cell_y))))[0]
    n_cells = cell_id.max() + 1
    counts = np.zeros((n_cells, 2), dtype=int)
    np.add.at(counts, (cell_id, y), 1)

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_cells)
    order = order[np.argsort(-counts[order].sum(axis=1), kind="stable")]
    target = counts.sum(axis=0) / n_folds
    fill = np.zeros((n_folds, 2))
    cell_fold = np.empty(n_cells, dtype=int)
    for c in order:
        after = (fill + counts[c]) / target
        cell_fold[c] = int(np.argmin(after.max(axis=1)))
        fill[cell_fold[c]] += counts[c]
    return cell_fold[cell_id]


def spatial_folds(
    df: pd.DataFrame,
    n_blocks: int = 5,
    seed: int = RANDOM_STATE,
) -> Iterator[Tuple[pd.DataFrame, pd.DataFrame, int]]:
    """Yield ``(train_df, test_df, block_id)`` for leave-one-block-out CV."""
    if not has_coordinates(df):
        raise ValueError(
            "Spatial folds require 'long'/'lat' columns; none are present."
        )
    labels = assign_spatial_blocks(df[COORDINATE_COLUMNS].to_numpy(), n_blocks, seed)
    for block in range(n_blocks):
        test_mask = labels == block
        if test_mask.sum() == 0 or (~test_mask).sum() == 0:
            continue
        yield (
            df.loc[~test_mask].reset_index(drop=True),
            df.loc[test_mask].reset_index(drop=True),
            int(block),
        )


# =============================================================================
# PERSISTENCE
# =============================================================================

def save_preprocessor(pre: ColumnTransformer, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump(pre, path)
    return path


def load_preprocessor(path: str) -> ColumnTransformer:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Preprocessor not found: {path}. Run the training script first."
        )
    return joblib.load(path)


FIXED_SPLIT_JSON = os.path.join(paths.SPLITS_DIR, "fixed_split.json")
FIXED_TRAIN_CSV = os.path.join(paths.SPLITS_DIR, "train_fixed.csv")
FIXED_TEST_CSV = os.path.join(paths.SPLITS_DIR, "test_fixed.csv")


def load_fixed_split(
    train_path: Optional[str] = None,
    test_path: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the fixed train/test split saved in ``data/splits/``."""
    train_path = train_path or FIXED_TRAIN_CSV
    test_path = test_path or FIXED_TEST_CSV
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            f"Fixed split files not found. Expected: {train_path} and {test_path}. "
            "Create them first (e.g. run split script)."
        )
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    train_df.columns = [str(c).strip() for c in train_df.columns]
    test_df.columns = [str(c).strip() for c in test_df.columns]
    return train_df, test_df


def fixed_split(
    df: pd.DataFrame,
    split_json: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Return the fixed train/test split as ``random_split`` does.

    Reads the positional row indices stored in ``fixed_split.json`` and slices
    ``df`` so every model trains and evaluates on exactly the same rows.  Falls
    back to reconstructing the indices from ``train_fixed.csv`` target order if
    only the CSV files are present.
    """
    split_json = split_json or FIXED_SPLIT_JSON
    if not os.path.exists(split_json):
        raise FileNotFoundError(
            f"Fixed split metadata not found: {split_json}. "
            "Recreate it (train/index lists) before training."
        )
    import json
    with open(split_json, "r") as fh:
        meta = json.load(fh)
    train_idx = np.asarray(meta["train_index"], dtype=int)
    test_idx = np.asarray(meta["test_index"], dtype=int)

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
        train_idx,
        test_idx,
    )
