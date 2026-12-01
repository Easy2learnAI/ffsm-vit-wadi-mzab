# -*- coding: utf-8 -*-
"""
xai_common.py - shared plumbing for the interpretability scripts
(``xai_importance.py`` and ``compute_all_shap.py``).

Responsibilities
----------------
* load a trained model together with its fitted preprocessor and config,
* rebuild the *same* train/test split used during training (same seed), so
  every explanation is computed on the correct rows,
* provide a model-agnostic probability function for both the ViT and the
  TabTransformer.

Nothing here writes to disk; each script owns its own outputs.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from ffsm import data_utils as du
from ffsm import paths

XAI_ROOT = paths.RESULTS_DIR

_MODEL_MODULES = {
    "vit": "ffsm.models.vit_opt",
    "tabtransformer": "ffsm.models.tabtransformer",
}


@dataclass
class Context:
    """Everything an interpretability script needs about one trained model."""
    model_name: str
    model: Any
    config: Dict[str, Any]
    preprocessor: Any
    feature_names: List[str]          # transformed feature names (model input)
    raw_features: List[str]           # original feature names (pre-encoding)
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: np.ndarray               # transformed, 2-D
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    seed: int
    artifacts_dir: str

    @property
    def expects_3d(self) -> bool:
        return self.config.get("input_kind", "flat") == "sequence"

    @property
    def outputs_logits(self) -> bool:
        return bool(self.config.get("outputs_logits", False))

    @property
    def patch_size(self) -> Optional[int]:
        return self.config.get("patch_size")

    @property
    def use_cls_token(self) -> bool:
        return bool(self.config.get("use_cls_token", False))

    def model_input(self, X_2d: np.ndarray) -> np.ndarray:
        X_2d = np.asarray(X_2d, dtype=np.float32)
        return X_2d[:, :, None] if self.expects_3d else X_2d

    def xai_dir(self, analysis: str) -> str:
        d = os.path.join(self.artifacts_dir, "xai", analysis)
        os.makedirs(d, exist_ok=True)
        return d


def load_context(model_name: str, artifacts_dir: Optional[str] = None) -> Context:
    """Load model + preprocessor + reconstruct the training split."""
    if model_name not in _MODEL_MODULES:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Choose from {sorted(_MODEL_MODULES)}.")

    module = importlib.import_module(_MODEL_MODULES[model_name])
    if artifacts_dir is None:
        artifacts_dir = module.DEFAULT_OUT
    model, config, pre = module.load_trained_model(artifacts_dir)

    df = du.load_original()
    raw_features = list(config["raw_features"])

    seed = int(config.get("seed", du.RANDOM_STATE))
    test_size = float(config.get("test_size", 0.30))
    train_df, test_df, _, _ = du.random_split(df, test_size=test_size, seed=seed)

    X_train, feature_names = du.transform_features(pre, train_df, raw_features)
    X_test, _ = du.transform_features(pre, test_df, raw_features)

    return Context(
        model_name=model_name,
        model=model,
        config=config,
        preprocessor=pre,
        feature_names=feature_names,
        raw_features=raw_features,
        train_df=train_df,
        test_df=test_df,
        X_train=X_train,
        X_test=X_test,
        y_train=train_df[du.TARGET_COLUMN].to_numpy().astype(int),
        y_test=test_df[du.TARGET_COLUMN].to_numpy().astype(int),
        seed=seed,
        artifacts_dir=artifacts_dir,
    )


# =============================================================================
# PREDICTION
# =============================================================================

def probability_fn(ctx: Context, max_batch: int = 1024) -> Callable[[np.ndarray], np.ndarray]:
    """Return ``f(X_2d) -> P(class 1)`` for SHAP / permutation importance."""
    import tensorflow as tf

    def f(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X[None, :]
        parts = []
        for start in range(0, X.shape[0], max_batch):
            chunk = ctx.model_input(X[start:start + max_batch])
            out = np.asarray(ctx.model(chunk, training=False)).reshape(-1)
            if ctx.outputs_logits:
                out = tf.nn.sigmoid(out).numpy()
            parts.append(out.astype(np.float64))
        return np.concatenate(parts) if len(parts) > 1 else parts[0]

    return f
