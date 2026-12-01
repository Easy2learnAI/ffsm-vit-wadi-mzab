# -*- coding: utf-8 -*-
"""
tabtransformer.py - standalone TabTransformer for tabular flood susceptibility,
trained with exactly the same leak-free protocol as ``vit_opt.py``.

The architecture uses one embedding token per feature, no [CLS] token and mean
pooling before the sigmoid head.  The training, evaluation and persistence code
follows ``vit_opt.py`` and is kept self-contained.

Usage::

    python -m ffsm.models.tabtransformer                       # train with defaults
    python -m ffsm.models.tabtransformer --epochs 50 --seed 7
    python -m ffsm.models.tabtransformer --out results/tabtransformer_seed7

Outputs (under ``--out``)
-------------------------
config.json, preprocessor.joblib, model.weights.h5, history.csv,
training_log.csv, metrics.json, predictions_test.csv
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_addons as tfa
from sklearn.model_selection import train_test_split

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
DEFAULT_OUT = os.path.join(ARTIFACTS_ROOT, "tabtransformer")

INPUT_KIND = "flat"             # TabTransformer consumes (n, F)
OUTPUTS_LOGITS = False          # head already applies sigmoid

# Architecture: fixed, reproducible variant of the notebook's RandomSearch
# default (the notebook's keras_tuner search is non-deterministic).
MODEL_PARAMS: Dict[str, Any] = dict(
    embedding_dim=128,
    depth=3,
    num_heads=4,
    mlp_dim=256,
    num_classes=1,
    dropout=0.1,
    sd_survival_probability=0.9,
    attention_bias=False,
    attention_dropout=0.1,
)


@dataclass
class TrainConfig:
    """Everything needed to reproduce a run, in one place."""
    epochs: int = 100
    batch_size: int = 32
    buffer_size: int = 1000
    learning_rate: float = 1e-3
    patience: int = 15
    monitor: str = "val_roc_auc"
    test_size: float = 0.30
    val_size: float = 0.20
    augment: bool = True
    use_fixed_split: bool = True    # use data/splits/train_fixed.csv + test_fixed.csv
    seed: int = du.RANDOM_STATE
    out_dir: str = DEFAULT_OUT
    params: Dict[str, Any] = field(default_factory=lambda: dict(MODEL_PARAMS))


# =============================================================================
# ARCHITECTURE
# =============================================================================

class FeatureEmbedding(tf.keras.layers.Layer):
    """Project every feature value to ``embedding_dim`` and add a per-feature
    learned "type" embedding so slot identity is preserved."""

    def __init__(self, n_features: int, embedding_dim: int, dropout: float = 0.1,
                 **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.embedding_dim = embedding_dim
        self.feature_projection = self.add_weight(
            name="feature_projection", shape=(n_features, embedding_dim),
            initializer="glorot_uniform", trainable=True)
        self.projection_bias = self.add_weight(
            name="projection_bias", shape=(embedding_dim,),
            initializer="zeros", trainable=True)
        self.feature_embedding = self.add_weight(
            name="feature_embedding", shape=(n_features, embedding_dim),
            initializer="glorot_uniform", trainable=True)
        self.dropout = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training: bool = False):
        x = tf.convert_to_tensor(inputs, dtype=tf.float32)
        x = x[:, :, tf.newaxis] * self.feature_projection + self.projection_bias
        x = x + tf.reshape(self.feature_embedding,
                           (1, self.n_features, self.embedding_dim))
        return self.dropout(x, training=training)


class MLP(tf.keras.layers.Layer):
    """Feed-forward block with GELU activation."""

    def __init__(self, mlp_dim: int, out_dim: Optional[int] = None,
                 dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.mlp_dim = mlp_dim
        self.out_dim = out_dim
        self.dropout_rate = dropout

    def build(self, input_shape):
        self.dense1 = tf.keras.layers.Dense(self.mlp_dim)
        self.activation1 = tf.keras.layers.Activation("gelu")
        self.dropout1 = tf.keras.layers.Dropout(self.dropout_rate)
        self.dense2 = tf.keras.layers.Dense(
            self.out_dim if self.out_dim is not None else input_shape[-1])
        self.dropout2 = tf.keras.layers.Dropout(self.dropout_rate)
        super().build(input_shape)

    def call(self, inputs, training: bool = False):
        x = self.dense1(inputs)
        x = self.activation1(x)
        x = self.dropout1(x, training=training)
        x = self.dense2(x)
        return self.dropout2(x, training=training)


class TransformerBlock(tf.keras.layers.Layer):
    """Pre-norm self-attention with stochastic depth and a post-norm MLP."""

    def __init__(self, num_heads: int, embedding_dim: int, mlp_dim: int,
                 attention_dropout: float = 0.1, dropout: float = 0.1,
                 sd_survival_probability: float = 1.0, attention_bias: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.norm_before = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embedding_dim // num_heads,
            use_bias=attention_bias, dropout=attention_dropout)
        self.stochastic_depth = tfa.layers.StochasticDepth(sd_survival_probability)
        self.norm_after = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = MLP(mlp_dim=mlp_dim, dropout=dropout)

    def build(self, input_shape):
        super().build(input_shape)
        self.attn._build_from_signature(input_shape, input_shape)

    def call(self, inputs, training: bool = False):
        x = self.norm_before(inputs, training=training)
        x = self.attn(x, x, training=training)
        x = self.stochastic_depth([inputs, x], training=training)
        x2 = self.norm_after(x, training=training)
        x2 = self.mlp(x2, training=training)
        return self.stochastic_depth([x, x2], training=training)

    def get_attention_scores(self, inputs):
        x = self.norm_before(inputs, training=False)
        _, weights = self.attn(x, x, training=False, return_attention_scores=True)
        return weights


class TabTransformer(tf.keras.Model):
    """Embedding -> transformer blocks -> LayerNorm -> mean pool -> sigmoid."""

    def __init__(self, n_features: int, embedding_dim: int = 128, depth: int = 3,
                 num_heads: int = 4, mlp_dim: int = 256, num_classes: int = 1,
                 dropout: float = 0.1, sd_survival_probability: float = 1.0,
                 attention_bias: bool = False, attention_dropout: float = 0.1,
                 **kwargs):
        super().__init__(**kwargs)
        self.n_features = n_features
        self.embedding_dim = embedding_dim
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim

        self.embeddings = FeatureEmbedding(n_features, embedding_dim, dropout)
        sd = tf.linspace(1.0, sd_survival_probability, depth)
        self.blocks = [
            TransformerBlock(
                num_heads=num_heads, embedding_dim=embedding_dim, mlp_dim=mlp_dim,
                attention_dropout=attention_dropout,
                sd_survival_probability=float(sd[i].numpy().item()),
                dropout=dropout, attention_bias=attention_bias)
            for i in range(depth)
        ]
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.pool = tf.keras.layers.GlobalAveragePooling1D()
        self.head = tf.keras.layers.Dense(num_classes, activation="sigmoid")

    def call(self, inputs, training: bool = False):
        x = self.embeddings(inputs, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.norm(x, training=training)
        return self.head(self.pool(x))

    # ---- XAI helpers (read-only) -----------------------------------------
    def get_attention_maps(self, inputs) -> List[tf.Tensor]:
        x = self.embeddings(inputs, training=False)
        maps = []
        for block in self.blocks:
            maps.append(block.get_attention_scores(x))
            x = block(x, training=False)
        return maps

    def get_representation(self, inputs):
        x = self.embeddings(inputs, training=False)
        for block in self.blocks:
            x = block(x, training=False)
        x = self.norm(x, training=False)
        return self.pool(x)


# =============================================================================
# BUILD / COMPILE / CALLBACKS
# =============================================================================

def build_model(n_features: int, params: Optional[Dict[str, Any]] = None) -> TabTransformer:
    """Instantiate and materialise the TabTransformer weights."""
    params = dict(MODEL_PARAMS) if params is None else dict(params)
    model = TabTransformer(n_features=n_features, **params)
    model(tf.zeros((1, n_features), dtype=tf.float32))  # build
    return model


def compile_model(model: TabTransformer, learning_rate: float = 1e-3) -> TabTransformer:
    """Adam + BCE-on-probabilities + ROC-AUC metric."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.AUC(name="roc_auc", curve="ROC")],
    )
    return model


def create_callbacks(save_dir: str, monitor: str = "val_roc_auc",
                     patience: int = 15, mode: str = "max") -> List[tf.keras.callbacks.Callback]:
    ensure_dir(save_dir)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(save_dir, "best_model.weights.h5"),
            monitor=monitor, save_best_only=True, save_weights_only=True,
            verbose=1, mode=mode),
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True,
            verbose=1, mode=mode),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=5, min_lr=1e-6,
            verbose=1, mode=mode),
        tf.keras.callbacks.CSVLogger(os.path.join(save_dir, "training_log.csv")),
    ]


def make_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                 buffer_size: int = 1000, augment: bool = False):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(buffer_size, seed=du.RANDOM_STATE)
    if augment:
        def _augment(xb, yb):
            return xb + tf.random.normal(tf.shape(xb), 0.0, 0.01), yb
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


# =============================================================================
# DATA PREPARATION (split first, fit on train only)
# =============================================================================

def prepare_train_val_test(cfg: TrainConfig) -> Dict[str, Any]:
    df = du.load_original()
    feature_cols = du.raw_feature_columns(df)

    if cfg.use_fixed_split:
        train_df, test_df, train_idx, test_idx = du.fixed_split(df)
    else:
        train_df, test_df, train_idx, test_idx = du.random_split(
            df, test_size=cfg.test_size, seed=cfg.seed)

    pre = du.fit_preprocessor(train_df, feature_cols)
    X_train_full, feature_names = du.transform_features(pre, train_df, feature_cols)
    X_test, _ = du.transform_features(pre, test_df, feature_cols)

    y_train_full = train_df[du.TARGET_COLUMN].to_numpy().astype(np.float32)
    y_test = test_df[du.TARGET_COLUMN].to_numpy().astype(np.float32)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=cfg.val_size,
        stratify=y_train_full, random_state=cfg.seed, shuffle=True)

    return dict(
        preprocessor=pre,
        feature_names=feature_names,
        raw_features=feature_cols,
        x_train=X_tr, y_train=y_tr.reshape(-1, 1),
        x_val=X_val, y_val=y_val.reshape(-1, 1),
        x_test=X_test, y_test=y_test.reshape(-1, 1),
        coords_test=test_df[du.COORDINATE_COLUMNS].to_numpy() if du.has_coordinates(df) else None,
        n_train=len(y_tr), n_val=len(y_val), n_test=len(y_test),
        n_features=X_train_full.shape[1],
        train_index=train_idx, test_index=test_idx,
    )


# =============================================================================
# TRAINING
# =============================================================================

def train(cfg: Optional[TrainConfig] = None) -> Dict[str, Any]:
    cfg = cfg or TrainConfig()
    out_dir = ensure_dir(cfg.out_dir)
    set_global_seed(cfg.seed)

    print("=" * 78)
    print("TabTransformer - training")
    print("=" * 78)
    data = prepare_train_val_test(cfg)
    print(f"Transformed features ({data['n_features']}): {data['feature_names']}")
    print(f"Split sizes -> train {data['n_train']} | val {data['n_val']} "
          f"| test {data['n_test']}")

    model = build_model(data["n_features"], cfg.params)
    compile_model(model, cfg.learning_rate)

    train_ds = make_dataset(data["x_train"], data["y_train"], cfg.batch_size,
                            shuffle=True, buffer_size=cfg.buffer_size,
                            augment=cfg.augment)
    val_ds = make_dataset(data["x_val"], data["y_val"], cfg.batch_size, shuffle=False)

    callbacks = create_callbacks(out_dir, cfg.monitor, cfg.patience, mode="max")
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs,
                        callbacks=callbacks, verbose=1)

    y_prob = predict_probabilities(model, data["x_test"],
                                   outputs_logits=OUTPUTS_LOGITS,
                                   expects_3d_input=False)
    y_true = data["y_test"].ravel().astype(int)
    metrics = binary_classification_metrics(y_true, y_prob)
    metrics.update(model="tabtransformer",
                   split=("fixed" if cfg.use_fixed_split else "random"),
                   n_features=int(data["n_features"]),
                   n_train=int(data["n_train"]), n_val=int(data["n_val"]),
                   n_test=int(data["n_test"]), timestamp=utc_timestamp())

    print(f"\nHeld-out test ROC-AUC: {metrics['roc_auc']:.4f} | "
          f"accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

    model.save_weights(os.path.join(out_dir, "model.weights.h5"))
    du.save_preprocessor(data["preprocessor"], os.path.join(out_dir, "preprocessor.joblib"))
    pd.DataFrame(history.history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    save_json(asdict(cfg), os.path.join(out_dir, "train_config.json"))
    save_json({
        "model_name": "tabtransformer",
        "family": "tabtransformer",
        "input_kind": INPUT_KIND,
        "outputs_logits": OUTPUTS_LOGITS,
        "feature_names": data["feature_names"],
        "raw_features": data["raw_features"],
        "target": du.TARGET_COLUMN,
        "params": cfg.params,
        "n_features": int(data["n_features"]),
        "use_cls_token": False,
        "patch_size": None,
        "seed": cfg.seed,
        "test_size": cfg.test_size,
    }, os.path.join(out_dir, "config.json"))
    save_json(metrics, os.path.join(out_dir, "metrics.json"))
    save_predictions_csv(y_true, y_prob, os.path.join(out_dir, "predictions_test.csv"))

    print(f"\nArtifacts written to: {out_dir}")
    return {"model": model, "metrics": metrics, "data": data, "out_dir": out_dir,
            "history": history}


# =============================================================================
# LOADING FOR INTERPRETABILITY
# =============================================================================

def load_trained_model(artifacts_dir: str = DEFAULT_OUT) -> Tuple[TabTransformer, Dict[str, Any], Any]:
    """Rebuild the TabTransformer and load preprocessor + weights."""
    from ffsm.utils import load_json

    config = load_json(os.path.join(artifacts_dir, "config.json"))
    model = build_model(config["n_features"], config["params"])
    weights = os.path.join(artifacts_dir, "model.weights.h5")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"Model weights not found: {weights}")
    model.load_weights(weights)
    pre = du.load_preprocessor(os.path.join(artifacts_dir, "preprocessor.joblib"))
    return model, config, pre


# =============================================================================
# CLI
# =============================================================================

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the standalone TabTransformer on features.csv.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    p.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    p.add_argument("--learning-rate", type=float, default=TrainConfig.learning_rate)
    p.add_argument("--patience", type=int, default=TrainConfig.patience)
    p.add_argument("--test-size", type=float, default=TrainConfig.test_size)
    p.add_argument("--val-size", type=float, default=TrainConfig.val_size)
    p.add_argument("--use-fixed-split", action="store_true",
                   default=TrainConfig.use_fixed_split,
                   help="use data/splits/train_fixed.csv + test_fixed.csv")
    p.add_argument("--no-fixed-split", dest="use_fixed_split",
                   action="store_false",
                   help="use a fresh stratified random split instead")
    p.add_argument("--seed", type=int, default=TrainConfig.seed)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--out", type=str, default=DEFAULT_OUT)
    return p.parse_args(argv)


def main(argv=None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, patience=args.patience,
        test_size=args.test_size, val_size=args.val_size, seed=args.seed,
        use_fixed_split=args.use_fixed_split,
        augment=not args.no_augment, out_dir=args.out,
    )
    return train(cfg)


if __name__ == "__main__":
    main()
