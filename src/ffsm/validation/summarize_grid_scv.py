# -*- coding: utf-8 -*-
"""
summarize_grid_scv.py - summarise the class-balanced grid-block spatial CV
(results/*_spatial_cv_grid) next to the KMeans-block SCV and the held-out split.

Output:
    results/scv_grid_summary.csv          per-fold and pooled metrics for each model

Run after ``spatial_cv --scheme grid`` (ViT, FTT) and ``rf_spatial_cv --scheme grid``::

    python -m ffsm.validation.summarize_grid_scv
"""

import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from ffsm import paths

MODELS = [('ViT', 'vit', 'vit_opt'), ('FTT', 'tabtransformer', 'tabtransformer'), ('RF', 'rf', 'rf_baseline')]

rows = []
for name, key, fixed in MODELS:
    held = json.load(open(paths.results(fixed, 'metrics.json')))
    folds = [pd.read_csv(paths.results(f'{key}_spatial_cv_grid', 'folds', f'fold_{i:02d}', 'predictions_test.csv')).assign(fold=i)
             for i in range(5)]
    aucs, accs = [], []
    for f in folds:
        pos, neg = f[f.y_true == 1], f[f.y_true == 0]
        auc = roc_auc_score(f.y_true, f.y_prob)
        acc = (f.y_pred == f.y_true).mean()
        aucs.append(auc); accs.append(acc)
        rows.append({'model': name, 'fold': int(f.fold.iloc[0]), 'n': len(f), 'n_flood': len(pos), 'n_nonflood': len(neg),
                     'auc': auc, 'acc': acc, 'sens': (pos.y_pred == 1).mean(), 'spec': (neg.y_pred == 0).mean()})
    allp = pd.concat(folds)
    p_auc = roc_auc_score(allp.y_true, allp.y_prob)
    p_acc = (allp.y_pred == allp.y_true).mean()
    rows.append({'model': name, 'fold': 'pooled', 'n': len(allp), 'n_flood': int(allp.y_true.sum()),
                 'n_nonflood': int((allp.y_true == 0).sum()), 'auc': p_auc, 'acc': p_acc,
                 'sens': (allp[allp.y_true == 1].y_pred == 1).mean(), 'spec': (allp[allp.y_true == 0].y_pred == 0).mean()})
    rows.append({'model': name, 'fold': 'mean_sd', 'auc': np.mean(aucs), 'acc': np.mean(accs),
                 'auc_sd': np.std(aucs, ddof=1), 'acc_sd': np.std(accs, ddof=1)})
    print(f"{name}: fold AUC {np.mean(aucs):.4f} +/- {np.std(aucs, ddof=1):.4f} | pooled AUC {p_auc:.4f} "
          f"(gap {100 * (p_auc - held['roc_auc']):+.2f} pp) | pooled acc {100 * p_acc:.2f}% "
          f"(gap {100 * (p_acc - held['accuracy']):+.2f} pp)")

out = pd.DataFrame(rows)
out.to_csv(paths.results('scv_grid_summary.csv'), index=False)
print(out[out.fold.apply(lambda v: isinstance(v, int))].round(4).to_string(index=False))
