# -*- coding: utf-8 -*-
"""
screening_by_partition.py - repeat the factor screening (Spearman, Information Gain
Ratio, VIF) on label-safe partitions to check whether the exclusion decisions depend
on data outside the training set.

Partitions: full inventory (N=597, the reference screening), the development set of
the fixed split (N=417), and the training blocks of each KMeans SCV fold.

Outputs (results/):
    screening_by_partition.csv        IGR, VIF and decisions per partition
    screening_spearman_dev.csv        Spearman matrix on the development set
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ffsm import data_utils as du
from ffsm import paths

CANDIDATES = ['TPI', 'lithology_raster', 'STI', 'TWI1', 'LULC1', 'Slope1', 'HillShade1',
              'Hdistance1', 'Curvature1', 'Aspect1', 'NDVI0', 'rainfall1', 'DEM', 'Acc2']
PRESCREEN = ['SPI', 'TRI']                       # removed earlier by the VIF pre-screen
CATEGORICAL = ['lithology_raster', 'LULC1']
N_BINS = 10                                      # equal-frequency bins for continuous factors
R_THRESHOLD, IGR_KEEP = 0.70, 0.05


def entropy(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()


def gain_ratio(x, y, categorical):
    if categorical:
        codes = pd.factorize(x)[0]
    else:
        codes = pd.qcut(pd.Series(x).rank(method='first'), N_BINS, labels=False).to_numpy()
    h, cond, split = entropy(y), 0.0, 0.0
    for v in np.unique(codes):
        m = codes == v
        w = m.mean()
        cond += w * entropy(y[m])
        split -= w * np.log2(w)
    return (h - cond) / split if split > 0 else 0.0


def vif(X):
    Z = (X - X.mean(0)) / X.std(0)
    out = []
    for j in range(Z.shape[1]):
        others = np.delete(Z, j, axis=1)
        beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(Z)), others], Z[:, j], rcond=None)
        resid = Z[:, j] - np.c_[np.ones(len(Z)), others] @ beta
        r2 = 1 - resid.var() / Z[:, j].var()
        out.append(1 / max(1 - r2, 1e-12))
    return np.array(out)


def stepwise_vif(df, cols, threshold=10.0):
    cols, removed = list(cols), []
    while True:
        v = vif(df[cols].to_numpy(float))
        if v.max() < threshold:
            return removed, dict(zip(cols, v))
        worst = cols[int(v.argmax())]
        removed.append(worst)
        cols.remove(worst)


def screen(df):
    y = df[du.TARGET_COLUMN].to_numpy().astype(int)
    igr = {c: gain_ratio(df[c].to_numpy(), y, c in CATEGORICAL) for c in CANDIDATES}
    rho = spearmanr(df[CANDIDATES].to_numpy()).correlation
    rho = pd.DataFrame(rho, index=CANDIDATES, columns=CANDIDATES)
    excluded = set()
    flagged = []
    for i, a in enumerate(CANDIDATES):
        for b in CANDIDATES[i + 1:]:
            if abs(rho.loc[a, b]) >= R_THRESHOLD:
                flagged.append(f'{a}-{b} ({rho.loc[a, b]:+.3f})')
                if not (igr[a] > IGR_KEEP and igr[b] > IGR_KEEP):
                    excluded.add(a if igr[a] < igr[b] else b)
    continuous = [c for c in CANDIDATES + PRESCREEN if c not in CATEGORICAL]
    vif_removed, _ = stepwise_vif(df, continuous)
    return igr, rho, sorted(excluded), flagged, vif_removed


def main():
    raw = pd.read_csv(du.resolve_features_csv())
    raw.columns = [str(c).strip() for c in raw.columns]
    coords = du.load_original()[du.COORDINATE_COLUMNS]
    assert len(raw) == len(coords) == 597
    meta = json.load(open(du.FIXED_SPLIT_JSON))
    paths.ensure(paths.RESULTS_DIR)
    blocks = du.assign_spatial_blocks(coords.to_numpy(), 5, du.RANDOM_STATE)
    print('block sizes', np.bincount(blocks).tolist())

    partitions = {'full_inventory': raw, 'development_set': raw.iloc[meta['train_index']]}
    for b in range(5):
        partitions[f'scv_fold{b}_train'] = raw[blocks != b]

    rows = []
    for name, part in partitions.items():
        igr, rho, excluded, flagged, vif_removed = screen(part.reset_index(drop=True))
        order = sorted(igr, key=igr.get, reverse=True)
        rows.append({'partition': name, 'n': len(part),
                     'spearman_excluded': ';'.join(excluded) or '-',
                     'flagged_pairs': ';'.join(flagged),
                     'vif_stepwise_removed': ';'.join(vif_removed) or '-',
                     'igr_rank': ';'.join(order),
                     **{f'igr_{c}': round(v, 4) for c, v in igr.items()}})
        if name == 'development_set':
            rho.round(3).to_csv(paths.results('screening_spearman_dev.csv'))
        print(f'{name:18s} n={len(part):3d}  excluded={excluded}  vif_removed={vif_removed}  flagged={flagged}')

    res = pd.DataFrame(rows)
    res.to_csv(paths.results('screening_by_partition.csv'), index=False)

    # Agreement of the recomputed full-inventory IGR with the original Scores.csv
    orig = pd.read_csv(paths.SCORES_CSV).set_index('Feature')['Gain ratio']
    name_map = {'Aspect': 'Aspect1', 'Curvature': 'Curvature1', 'Accumualtion': 'Acc2', 'STI': 'STI', 'TPI': 'TPI',
                'TWI': 'TWI1', 'HillShade': 'HillShade1', 'Slope': 'Slope1', 'rainfall': 'rainfall1', 'NDVI': 'NDVI0',
                'LULC': 'LULC1', 'lithology': 'lithology_raster', 'H_distance': 'Hdistance1', 'DEM': 'DEM'}
    full = res.set_index('partition').loc['full_inventory']
    cmp = pd.DataFrame({'original': orig.rename(index=name_map),
                        'recomputed_full': [full[f'igr_{name_map[k]}'] for k in orig.index]})
    from scipy.stats import spearmanr as sr
    print('rank agreement with Scores.csv (Spearman):', round(sr(cmp.original, cmp.recomputed_full).correlation, 3))
    print(cmp.sort_values('original', ascending=False).round(4).to_string())


if __name__ == '__main__':
    main()
