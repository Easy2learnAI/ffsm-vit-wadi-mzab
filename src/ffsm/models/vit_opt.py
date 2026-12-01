# -*- coding: utf-8 -*-
"""
vit_opt.py - standalone Vision Transformer (ViT) for tabular flood
susceptibility, with a leak-free split-first protocol.

This file is completely self-contained: it holds the architecture, the training
loop, persistence and a small CLI.  It can be imported by the interpretability
scripts (they only need ``build_model`` / ``load_trained_model``) or executed
directly::

    python -m ffsm.models.vit_opt                        # train with the defaults
    python -m ffsm.models.vit_opt --epochs 50 --seed 7
    python -m ffsm.models.vit_opt --out results/vit_seed7

Protocol
--------
1. ``features.csv`` is loaded (raw factors, not pre-encoded).
2. The dataset is split into train/test *before* any preprocessing.
3. One-hot encoding and min-max scaling are fitted on the training split only
   and applied to the test split.
4. A stratified validation split is carved out of the training split.
5. The model is trained with early stopping on ``val_roc_auc`` and evaluated
   once on the held-out test set.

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
DEFAULT_OUT = os.path.join(ARTIFACTS_ROOT, "vit_opt")

INPUT_KIND = "sequence"          # ViT consumes (n, F, 1)
OUTPUTS_LOGITS = True            # head returns logits -> apply sigmoid


def _vs_init() -> tf.keras.initializers.Initializer:
    """Fresh VarianceScaling initializer (one instance per weight tensor)."""
    return tf.keras.initializers.VarianceScaling(
        scale=2.0, mode="fan_in", distribution="truncated_normal")


# =============================================================================
# HYPER-PARAMETERS
# =============================================================================

# Architecture of the ViT.
MODEL_PARAMS: Dict[str, Any] = dict(
    patch_size=7,
    hidden_size=256,
    depth=6,
    num_heads=8,
    mlp_dim=512,
    num_classes=1,
    dropout=0.1,
    attention_dropout=0.1,
    projection_dropout=0.1,
    sd_survival_probability=0.95,
    attention_bias=False,
    use_cls_token=True,
)


@dataclass
class TrainConfig:
    """Everything needed to reproduce a run, in one place."""
    epochs: int = 2
    batch_size: int = 32
    buffer_size: int = 1000
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 15
    monitor: str = "val_roc_auc"
    test_size: float = 0.30
    val_size: float = 0.20          # fraction of the training split
    augment: bool = True
    use_fixed_split: bool = True    # use data/splits/train_fixed.csv + test_fixed.csv
    seed: int = du.RANDOM_STATE
    out_dir: str = DEFAULT_OUT
    params: Dict[str, Any] = field(default_factory=lambda: dict(MODEL_PARAMS))


# =============================================================================
# ARCHITECTURE
# =============================================================================

class ViTEmbeddings(tf.keras.layers.Layer):
    """Patch embedding via a Dense projection, with an optional [CLS] token."""

    def __init__(self, patch_size: int, hidden_size: int, dropout: float = 0.0,
                 use_cls_token: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_cls_token = use_cls_token
        self.patch_projection = tf.keras.layers.Dense(
            hidden_size, kernel_initializer=_vs_init(), name="patch_projection")
        self.dropout = tf.keras.layers.Dropout(rate=dropout)

    def build(self, input_shape):
        seq_len = input_shape[1]
        self.num_patches = (seq_len + self.patch_size - 1) // self.patch_size
        if self.use_cls_token:
            self.cls_token = self.add_weight(
                shape=(1, 1, self.hidden_size), initializer=_vs_init(),
                trainable=True, name="cls_token")
        num_positions = self.num_patches + (1 if self.use_cls_token else 0)
        self.position_embeddings = self.add_weight(
            shape=(1, num_positions, self.hidden_size), initializer=_vs_init(),
            trainable=True, name="position_embeddings")
        super().build(input_shape)

    def call(self, inputs, training: bool = False):
        seq_len = tf.shape(inputs)[1]
        pad_len = (self.patch_size - (seq_len % self.patch_size)) % self.patch_size
        inputs = tf.pad(inputs, [[0, 0], [0, pad_len], [0, 0]])
        batch_size = tf.shape(inputs)[0]
        patched = tf.reshape(
            inputs, [batch_size, -1, self.patch_size * tf.shape(inputs)[-1]])
        embeddings = self.patch_projection(patched)
        if self.use_cls_token:
            cls = tf.tile(self.cls_token, [batch_size, 1, 1])
            embeddings = tf.concat([cls, embeddings], axis=1)
        embeddings = embeddings + self.position_embeddings
        return self.dropout(embeddings, training=training)


class MLP(tf.keras.layers.Layer):
    """Transformer feed-forward block with GELU activation."""

    def __init__(self, mlp_dim: int, out_dim: Optional[int] = None,
                 dropout: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.dense1 = tf.keras.layers.Dense(mlp_dim, kernel_initializer=_vs_init(), name="fc1")
        self.act = tf.keras.layers.Activation(tf.nn.gelu)
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.dense2 = tf.keras.layers.Dense(
            out_dim if out_dim else mlp_dim, kernel_initializer=_vs_init(), name="fc2")
        self.dropout2 = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training: bool = False):
        x = self.dense1(inputs)
        x = self.act(x)
        x = self.dropout1(x, training=training)
        x = self.dense2(x)
        return self.dropout2(x, training=training)


class Block(tf.keras.layers.Layer):
    """Pre-norm transformer block with optional stochastic depth."""

    def __init__(self, num_heads: int, attention_dim: int, mlp_dim: int,
                 attention_dropout: float = 0.0, projection_dropout: float = 0.0,
                 sd_survival_probability: float = 1.0, attention_bias: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=attention_dim // num_heads,
            value_dim=attention_dim // num_heads,
            use_bias=attention_bias,
            attention_axes=1,
            dropout=attention_dropout,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=2.0, mode="fan_in", distribution="truncated_normal"),
        )
        self.attn_dropout = tf.keras.layers.Dropout(projection_dropout)
        self.use_stochastic_depth = sd_survival_probability < 1.0
        if self.use_stochastic_depth:
            self.stochastic_depth = tfa.layers.StochasticDepth(sd_survival_probability)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = MLP(mlp_dim=mlp_dim, out_dim=attention_dim,
                       dropout=projection_dropout)

    def build(self, input_shape):
        self.attn._build_from_signature(input_shape, input_shape)
        super().build(input_shape)

    def call(self, inputs, training: bool = False):
        x = self.norm1(inputs, training=training)
        x = self.attn(x, x, training=training)
        x = self.attn_dropout(x, training=training)
        if self.use_stochastic_depth and training:
            x = self.stochastic_depth([inputs, x], training=training)
        else:
            x = inputs + x
        x2 = self.norm2(x, training=training)
        x2 = self.mlp(x2, training=training)
        if self.use_stochastic_depth and training:
            return self.stochastic_depth([x, x2], training=training)
        return x + x2

    def get_attention_scores(self, inputs):
        """Attention weights ``(batch, heads, tokens, tokens)`` for XAI."""
        x = self.norm1(inputs, training=False)
        _, weights = self.attn(x, x, training=False, return_attention_scores=True)
        return weights


class VisionTransformer(tf.keras.Model):
    """Pre-norm ViT whose classification head reads the [CLS] token."""

    def __init__(self, patch_size: int, hidden_size: int, depth: int,
                 num_heads: int, mlp_dim: int, num_classes: int,
                 dropout: float = 0.0, attention_dropout: float = 0.0,
                 projection_dropout: float = 0.0, sd_survival_probability: float = 1.0,
                 attention_bias: bool = False, use_cls_token: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.num_classes = num_classes
        self.use_cls_token = use_cls_token

        self.embeddings = ViTEmbeddings(
            patch_size=patch_size, hidden_size=hidden_size, dropout=dropout,
            use_cls_token=use_cls_token, name="embeddings")

        sd_rates = (tf.linspace(1.0, sd_survival_probability, depth)
                    if sd_survival_probability < 1.0 else [1.0] * depth)
        self.blocks = [
            Block(num_heads=num_heads, attention_dim=hidden_size, mlp_dim=mlp_dim,
                  attention_dropout=attention_dropout,
                  projection_dropout=projection_dropout,
                  sd_survival_probability=float(sd_rates[i]),
                  attention_bias=attention_bias, name=f"block_{i}")
            for i in range(depth)
        ]
        self.norm = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="norm")
        self.head = tf.keras.layers.Dense(
            num_classes,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=2.0, mode="fan_in", distribution="truncated_normal"),
            name="head")

    def call(self, inputs, training: bool = False):
        x = self.embeddings(inputs, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.norm(x, training=training)
        return self.head(x[:, 0])

    # ---- XAI helpers (read-only, never alter the forward pass) -----------
    def get_attention_maps(self, inputs) -> List[tf.Tensor]:
        x = self.embeddings(inputs, training=False)
        maps = []
        for block in self.blocks:
            maps.append(block.get_attention_scores(x))
            x = block(x, training=False)
        return maps

    def get_feature_representation(self, inputs, training: bool = False):
        x = self.embeddings(inputs, training=training)
        for block in self.blocks:
            x = block(x, training=training)
        x = self.norm(x, training=training)
        return x[:, 0]


# =============================================================================
# BUILD / COMPILE / CALLBACKS
# =============================================================================

def build_model(n_features: int, params: Optional[Dict[str, Any]] = None) -> VisionTransformer:
    """Instantiate and build the ViT so that ``summary()`` and weights work."""
    params = dict(MODEL_PARAMS) if params is None else dict(params)
    model = VisionTransformer(**params)
    model.build(input_shape=(None, n_features, 1))
    return model


def compile_model(model: VisionTransformer, learning_rate: float = 1e-3,
                  weight_decay: float = 1e-4) -> VisionTransformer:
    """AdamW + gradient clipping + BCE-from-logits and the standard metrics."""
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate, weight_decay=weight_decay, clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[
            tf.keras.metrics.AUC(from_logits=True, name="roc_auc"),
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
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
    """Build a ``tf.data`` pipeline; optional additive Gaussian noise."""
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
    """Load, split, fit the preprocessor on train only, return arrays."""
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

    def _3d(a):
        return a.reshape(-1, a.shape[-1], 1)

    return dict(
        preprocessor=pre,
        feature_names=feature_names,
        raw_features=feature_cols,
        x_train=_3d(X_tr), y_train=y_tr.reshape(-1, 1),
        x_val=_3d(X_val), y_val=y_val.reshape(-1, 1),
        x_test=_3d(X_test), y_test=y_test.reshape(-1, 1),
        coords_test=test_df[du.COORDINATE_COLUMNS].to_numpy() if du.has_coordinates(df) else None,
        n_train=len(y_tr), n_val=len(y_val), n_test=len(y_test),
        n_features=X_train_full.shape[1],
        train_index=train_idx, test_index=test_idx,
    )


# =============================================================================
# TRAINING
# =============================================================================

def train(cfg: Optional[TrainConfig] = None) -> Dict[str, Any]:
    """Run the full training/evaluation/persistence pipeline."""
    cfg = cfg or TrainConfig()
    out_dir = ensure_dir(cfg.out_dir)
    set_global_seed(cfg.seed)

    print("=" * 78)
    print("Vision Transformer (ViT) - training")
    print("=" * 78)
    data = prepare_train_val_test(cfg)
    print(f"Transformed features ({data['n_features']}): {data['feature_names']}")
    print(f"Split sizes -> train {data['n_train']} | val {data['n_val']} "
          f"| test {data['n_test']}")

    model = build_model(data["n_features"], cfg.params)
    compile_model(model, cfg.learning_rate, cfg.weight_decay)
    model.summary()

    train_ds = make_dataset(data["x_train"], data["y_train"], cfg.batch_size,
                            shuffle=True, buffer_size=cfg.buffer_size,
                            augment=cfg.augment)
    val_ds = make_dataset(data["x_val"], data["y_val"], cfg.batch_size, shuffle=False)

    callbacks = create_callbacks(out_dir, cfg.monitor, cfg.patience, mode="max")
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs,
                        callbacks=callbacks, verbose=1)

    # ---- evaluation on the held-out test set -----------------------------
    y_prob = predict_probabilities(model, data["x_test"].reshape(len(data["x_test"]), -1),
                                   outputs_logits=OUTPUTS_LOGITS,
                                   expects_3d_input=True)
    y_true = data["y_test"].ravel().astype(int)
    metrics = binary_classification_metrics(y_true, y_prob)
    metrics.update(model="vit_opt",
                   split=("fixed" if cfg.use_fixed_split else "random"),
                   n_features=int(data["n_features"]),
                   n_train=int(data["n_train"]), n_val=int(data["n_val"]),
                   n_test=int(data["n_test"]), timestamp=utc_timestamp())

    print(f"\nHeld-out test ROC-AUC: {metrics['roc_auc']:.4f} | "
          f"accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f}")

    # ---- persistence -----------------------------------------------------
    model.save_weights(os.path.join(out_dir, "model.weights.h5"))
    du.save_preprocessor(data["preprocessor"], os.path.join(out_dir, "preprocessor.joblib"))
    pd.DataFrame(history.history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    save_json(asdict(cfg), os.path.join(out_dir, "train_config.json"))
    save_json({
        "model_name": "vit_opt",
        "family": "vit",
        "input_kind": INPUT_KIND,
        "outputs_logits": OUTPUTS_LOGITS,
        "feature_names": data["feature_names"],
        "raw_features": data["raw_features"],
        "target": du.TARGET_COLUMN,
        "params": cfg.params,
        "n_features": int(data["n_features"]),
        "use_cls_token": bool(cfg.params.get("use_cls_token", True)),
        "patch_size": cfg.params.get("patch_size"),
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

def load_trained_model(artifacts_dir: str = DEFAULT_OUT) -> Tuple[VisionTransformer, Dict[str, Any], Any]:
    """Rebuild the model, load the fitted preprocessor and return them.

    Returns ``(model, config, preprocessor)``.  Used by every ``xai_*.py``
    script so they never rebuild the architecture by hand.
    """
    from ffsm.utils import load_json

    config_path = os.path.join(artifacts_dir, "config.json")
    config = load_json(config_path)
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
        description="Train the standalone ViT on features.csv.",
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
    p.add_argument("--no-augment", action="store_true",
                   help="disable Gaussian-noise augmentation")
    p.add_argument("--out", type=str, default=DEFAULT_OUT,
                   help="output directory for artifacts")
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
