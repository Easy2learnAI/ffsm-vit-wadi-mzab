# -*- coding: utf-8 -*-
"""
make_fixed_split.py - create the single fixed train/test split shared by every
model in this pipeline.

The split is derived once from the original ``features.csv`` (via
``data_utils.load_original``) using a stratified, shuffled split with a fixed
seed, then written to ``data/splits/`` as:

    train_fixed.csv   - the training rows (features + target + coords)
    test_fixed.csv    - the held-out test rows
    fixed_split.json  - the positional row indices + split metadata

Every model (``vit_opt.py``, ``tabtransformer.py``, ``rf_baseline.py``) reads
these files so they all train and evaluate on exactly the same rows.

Usage::

    python -m ffsm.preprocessing.make_fixed_split                     # reproduce the defaults
    python -m ffsm.preprocessing.make_fixed_split --test-size 0.3 --seed 42
    python -m ffsm.preprocessing.make_fixed_split --force             # overwrite existing files
"""

from __future__ import annotations

import argparse
import json
import os

from ffsm import data_utils as du


def main() -> None:
    p = argparse.ArgumentParser(description="Create the shared fixed train/test split.")
    p.add_argument("--test-size", type=float, default=0.30)
    p.add_argument("--seed", type=int, default=du.RANDOM_STATE)
    p.add_argument("--force", action="store_true",
                   help="overwrite existing split files")
    args = p.parse_args()

    train_path = du.FIXED_TRAIN_CSV
    test_path = du.FIXED_TEST_CSV
    split_path = du.FIXED_SPLIT_JSON
    os.makedirs(os.path.dirname(split_path), exist_ok=True)

    if not args.force and all(os.path.exists(p) for p in (train_path, test_path, split_path)):
        print("Fixed split already exists. Use --force to overwrite.")
        print(f"  {train_path}\n  {test_path}\n  {split_path}")
        return

    df = du.load_original()
    train_df, test_df, train_idx, test_idx = du.random_split(
        df, test_size=args.test_size, seed=args.seed)

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    with open(split_path, "w") as fh:
        json.dump({
            "seed": args.seed,
            "test_size": args.test_size,
            "n_total": int(len(df)),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
            "train_index": [int(i) for i in train_idx],
            "test_index": [int(i) for i in test_idx],
        }, fh, indent=2)

    pos_tr = int(train_df[du.TARGET_COLUMN].sum())
    pos_te = int(test_df[du.TARGET_COLUMN].sum())
    print("Fixed split written:")
    print(f"  train: {len(train_df):4d} rows ({pos_tr} positive)  -> {train_path}")
    print(f"  test : {len(test_df):4d} rows ({pos_te} positive)  -> {test_path}")
    print(f"  meta : {split_path}")


if __name__ == "__main__":
    main()
