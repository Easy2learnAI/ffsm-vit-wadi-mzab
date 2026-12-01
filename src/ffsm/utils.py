# -*- coding: utf-8 -*-
"""
utils.py - shared, side-effect-free helpers for the ffsm package.

This module deliberately contains no data loading and no model code: only
small, testable utilities that every other script reuses.

Provided
--------
* ``set_global_seed``      - one seed for ``random``, ``numpy`` and TF/Keras
* ``ensure_dir``           - idempotent directory creation
* ``save_json`` / ``load_json`` - JSON I/O that understands numpy scalars
* ``binary_classification_metrics`` - the single metric suite used everywhere
* ``predict_probabilities`` - robust batch prediction for both model families
* ``save_predictions_csv`` - per-sample predictions of a run

All functions are pure or write only to the path they are given.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# =============================================================================
# REPRODUCIBILITY AND FILESYSTEM
# =============================================================================

def set_global_seed(seed: int = 42) -> None:
    """Seed ``random``, ``numpy`` and TensorFlow/Keras in one call."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        try:  # deterministic ops: best effort, silently ignored when unsupported
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except Exception:
        # TensorFlow is optional for pure-data scripts.
        pass


def ensure_dir(path: str) -> str:
    """Create ``path`` (recursively) if needed and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def utc_timestamp() -> str:
    """ISO-8601 UTC timestamp, used in reports for provenance."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(obj: Any, path: str) -> str:
    """Write ``obj`` to ``path`` as pretty JSON, creating the parent dir."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    return path


def load_json(path: str) -> Any:
    """Read JSON from ``path``; raises FileNotFoundError with a clear message."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# =============================================================================
# PREDICTION AND METRICS
# =============================================================================

def predict_probabilities(
    model,
    X: np.ndarray,
    *,
    outputs_logits: bool,
    expects_3d_input: bool,
    batch_size: int = 1024,
) -> np.ndarray:
    """Return ``P(class 1)`` for ``X`` (2-D features) as a 1-D float array.

    Handles the two input conventions (``(n, F)`` and ``(n, F, 1)``) and the
    two output conventions (logits -> sigmoid, probabilities -> as-is).
    """
    import tensorflow as tf

    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 1:
        X = X[None, :]
    parts = []
    for start in range(0, X.shape[0], batch_size):
        chunk = X[start : start + batch_size]
        if expects_3d_input:
            chunk = chunk[:, :, None]
        out = np.asarray(model(chunk, training=False)).reshape(-1)
        if outputs_logits:
            out = tf.nn.sigmoid(out).numpy()
        parts.append(out.astype(np.float64))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """The single metric suite shared by every model and every evaluation."""
    y_true = np.asarray(y_true).ravel().astype(int)
    y_prob = np.asarray(y_prob).ravel().astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")

    return {
        "roc_auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


# =============================================================================
# OUTPUT
# =============================================================================

def save_predictions_csv(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: str,
    extra: Optional[Dict[str, Sequence[Any]]] = None,
) -> str:
    """Write per-sample ``y_true`` / ``y_prob`` / ``y_pred`` to CSV."""
    import pandas as pd

    ensure_dir(os.path.dirname(os.path.abspath(out_path)))
    y_prob = np.asarray(y_prob).ravel()
    data = {
        "y_true": np.asarray(y_true).ravel().astype(int),
        "y_prob": y_prob,
        "y_pred": (y_prob >= 0.5).astype(int),
    }
    if extra:
        for key, values in extra.items():
            data[key] = np.asarray(values).ravel()
    pd.DataFrame(data).to_csv(out_path, index=False)
    return out_path
