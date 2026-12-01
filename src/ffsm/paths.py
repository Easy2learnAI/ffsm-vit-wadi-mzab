# -*- coding: utf-8 -*-
"""
paths.py - single place where the repository layout is defined.

All code reads its inputs from ``data/`` and writes every output (models,
metrics, predictions, statistics) to ``results/``.  Both locations can be moved
with environment variables, e.g. to keep large outputs on another disk::

    FFSM_DATA_DIR      default: <repo>/data
    FFSM_RESULTS_DIR   default: <repo>/results

The repository root is found relative to this file, so the package must be
installed in editable mode (``pip install -e .``) or put on ``PYTHONPATH``
as ``src``.
"""

from __future__ import annotations

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))           # <repo>/src/ffsm
REPO_ROOT = os.path.dirname(os.path.dirname(PACKAGE_DIR))           # <repo>

DATA_DIR = os.environ.get("FFSM_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RAW_DIR = os.path.join(DATA_DIR, "raw")                             # inventory tables
SPLITS_DIR = os.path.join(DATA_DIR, "splits")                       # fixed train/test split
EXTERNAL_DIR = os.path.join(DATA_DIR, "external")                   # large inputs (not in git)

RESULTS_DIR = os.environ.get("FFSM_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))

# Inputs
FEATURES_CSV = os.path.join(RAW_DIR, "features.csv")
COORDS_CSV = os.path.join(RAW_DIR, "flood_n_flood.csv")
SCORES_CSV = os.path.join(RAW_DIR, "Scores.csv")
BASIN_DATAPOINTS_CSV = os.path.join(EXTERNAL_DIR, "All_Datapoints.csv")


def ensure(path: str) -> str:
    """Create ``path`` (a directory) if needed and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def results(*parts: str) -> str:
    """Path inside ``results/``."""
    return os.path.join(RESULTS_DIR, *parts)

