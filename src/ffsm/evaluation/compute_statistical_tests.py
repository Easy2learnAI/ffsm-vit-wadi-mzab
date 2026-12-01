# -*- coding: utf-8 -*-
"""
compute_statistical_tests.py - statistical comparison of the three models:
1. DeLong paired test for ROC-AUC
2. McNemar test for paired classification error
3. Bootstrap 95% Confidence Intervals (2,000 resamples)

Usage (redirect the console output to keep the full test log)::

    python -m ffsm.evaluation.compute_statistical_tests > results/statistical_tests_output.txt
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

from ffsm import paths

# Load predictions
vit = pd.read_csv(paths.results('vit_opt', 'predictions_test.csv'))
tab = pd.read_csv(paths.results('tabtransformer', 'predictions_test.csv'))
rf = pd.read_csv(paths.results('rf_baseline', 'predictions_test.csv'))

y_true = vit['y_true'].values
p_vit = vit['y_prob'].values
p_tab = tab['y_prob'].values
p_rf = rf['y_prob'].values

pred_vit = vit['y_pred'].values
pred_tab = tab['y_pred'].values
pred_rf = rf['y_pred'].values

N = len(y_true)

# ---------------------------------------------------------
# 1. DeLong's Test Implementation
# ---------------------------------------------------------
def compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2

def fast_delong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tz[r, :] = compute_midrank(predictions_sorted_transposed[r, :])
        # Within-class midranks (Sun & Xu, 2014); tz - tx then counts negatives ranked below each positive
        tx[r, :] = compute_midrank(predictions_sorted_transposed[r, :m])
        ty[r, :] = compute_midrank(predictions_sorted_transposed[r, m:])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov

def delong_paired_test(y_true, prob1, prob2):
    pos = y_true == 1
    m = np.sum(pos)
    n = np.sum(~pos)
    
    order = np.argsort(y_true)[::-1] # 1s first, then 0s
    preds = np.vstack([prob1[order], prob2[order]])
    
    aucs, cov = fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se_diff = np.sqrt(max(var_diff, 1e-12))
    z = diff / se_diff
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))
    ci_lower = diff - 1.96 * se_diff
    ci_upper = diff + 1.96 * se_diff
    return {
        'auc1': aucs[0],
        'auc2': aucs[1],
        'diff': diff,
        'se': se_diff,
        'z': z,
        'p_value': p_val,
        'ci95_diff': (ci_lower, ci_upper)
    }

print("=== DELONG PAIRED AUC TESTS ===")
delong_vit_tab = delong_paired_test(y_true, p_vit, p_tab)
delong_vit_rf = delong_paired_test(y_true, p_vit, p_rf)
delong_tab_rf = delong_paired_test(y_true, p_tab, p_rf)

for name, res in [('ViT vs TabTransformer', delong_vit_tab),
                  ('ViT vs Random Forest', delong_vit_rf),
                  ('TabTransformer vs Random Forest', delong_tab_rf)]:
    print(f"\n{name}:")
    print(f"  AUC 1: {res['auc1']:.4f}, AUC 2: {res['auc2']:.4f}")
    print(f"  Diff (AUC1 - AUC2): {res['diff']:+.4f} (95% CI: [{res['ci95_diff'][0]:+.4f}, {res['ci95_diff'][1]:+.4f}])")
    print(f"  Z-score: {res['z']:.4f}, p-value: {res['p_value']:.4f}")

# ---------------------------------------------------------
# 2. McNemar's Test Implementation
# ---------------------------------------------------------
def mcnemar_test(pred1, pred2, y_true):
    correct1 = (pred1 == y_true)
    correct2 = (pred2 == y_true)
    
    # b: model 1 correct, model 2 incorrect
    # c: model 1 incorrect, model 2 correct
    b = np.sum(correct1 & ~correct2)
    c = np.sum(~correct1 & correct2)
    
    # McNemar's test with continuity correction
    if (b + c) == 0:
        chi2 = 0.0
        p_val = 1.0
    else:
        chi2 = (abs(b - c) - 1.0)**2 / (b + c)
        p_val = 1 - stats.chi2.cdf(chi2, df=1)
    return {'b': int(b), 'c': int(c), 'chi2': chi2, 'p_value': p_val}

print("\n=== MCNEMAR PAIRED CLASSIFICATION TESTS ===")
mcnemar_vit_tab = mcnemar_test(pred_vit, pred_tab, y_true)
mcnemar_vit_rf = mcnemar_test(pred_vit, pred_rf, y_true)
mcnemar_tab_rf = mcnemar_test(pred_tab, pred_rf, y_true)

for name, res in [('ViT vs TabTransformer', mcnemar_vit_tab),
                  ('ViT vs Random Forest', mcnemar_vit_rf),
                  ('TabTransformer vs Random Forest', mcnemar_tab_rf)]:
    print(f"\n{name}:")
    print(f"  Discordant: Model 1 correct/Model 2 wrong = {res['b']}, Model 1 wrong/Model 2 correct = {res['c']}")
    print(f"  McNemar chi2 = {res['chi2']:.4f}, p-value = {res['p_value']:.4f}")

# ---------------------------------------------------------
# 3. Bootstrap 95% Confidence Intervals (2,000 resamples)
# ---------------------------------------------------------
print("\n=== 2,000 BOOTSTRAP RESAMPLES (95% CI) ===")
rng = np.random.default_rng(42)
B = 2000
boot_metrics = {m: {'auc': [], 'acc': [], 'f1': [], 'sens': [], 'spec': []}
                for m in ['ViT', 'TabTransformer', 'Random Forest']}

for _ in range(B):
    idx = rng.choice(N, size=N, replace=True)
    y_b = y_true[idx]
    if len(np.unique(y_b)) < 2:
        continue
    for name, p_prob, p_pred in [('ViT', p_vit, pred_vit),
                                 ('TabTransformer', p_tab, pred_tab),
                                 ('Random Forest', p_rf, pred_rf)]:
        pb = p_prob[idx]
        prb = p_pred[idx]
        tn = np.sum((y_b == 0) & (prb == 0))
        fp = np.sum((y_b == 0) & (prb == 1))
        fn = np.sum((y_b == 1) & (prb == 0))
        tp = np.sum((y_b == 1) & (prb == 1))
        
        boot_metrics[name]['auc'].append(roc_auc_score(y_b, pb))
        boot_metrics[name]['acc'].append((tp + tn) / len(y_b))
        boot_metrics[name]['f1'].append(f1_score(y_b, prb, zero_division=0))
        boot_metrics[name]['sens'].append(tp / (tp + fn) if (tp + fn) > 0 else 0)
        boot_metrics[name]['spec'].append(tn / (tn + fp) if (tn + fp) > 0 else 0)

summary_rows = []
for name in ['ViT', 'TabTransformer', 'Random Forest']:
    row = {'Model': name}
    for metric in ['auc', 'acc', 'f1', 'sens', 'spec']:
        vals = boot_metrics[name][metric]
        mean_v = np.mean(vals)
        ci_l = np.percentile(vals, 2.5)
        ci_u = np.percentile(vals, 97.5)
        row[f'{metric}_mean'] = mean_v
        row[f'{metric}_ci95'] = f"[{ci_l:.4f}, {ci_u:.4f}]"
        print(f"{name} {metric.upper()}: {mean_v:.4f} (95% CI: [{ci_l:.4f}, {ci_u:.4f}])")
    summary_rows.append(row)

res_df = pd.DataFrame(summary_rows)
res_df.to_csv(paths.results('bootstrap_confidence_intervals.csv'), index=False)
print("\nSaved bootstrap_confidence_intervals.csv successfully!")
