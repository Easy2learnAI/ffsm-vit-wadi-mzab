"""Read-only audit summaries computed from the stored runs.

(1) rank-based DeLong + paired bootstrap dAUC and exact McNemar on the held-out split,
(2) Random Forest Gini importance (MDI) and tree size, (3) areal zonation shares of the
basin predictions, (4) pooled out-of-fold metrics of the KMeans-block SCV.

Needs: results/{vit_opt,tabtransformer,rf_baseline}, results/*_spatial_cv and
results/basin_predictions_stride4.npz (ffsm.mapping.predict_basin --stride 4).

    python -m ffsm.evaluation.audit_runs
"""
import json, sys
import numpy as np, pandas as pd, joblib
from scipy import stats
from sklearn.metrics import roc_auc_score

from ffsm import paths

out = []
def log(s=""):
    print(s); out.append(s)

# ---------- DeLong (Sun & Xu 2014) + paired bootstrap ----------
def midrank(x):
    return stats.rankdata(x)  # average ranks == midranks

def delong(y, p1, p2):
    pos, neg = p1[y == 1], p1[y == 0]
    m, n = (y == 1).sum(), (y == 0).sum()
    V10, V01, aucs = [], [], []
    for p in (p1, p2):
        X, Y = p[y == 1], p[y == 0]
        tz = midrank(np.concatenate([X, Y])); tx = midrank(X); ty = midrank(Y)
        v10 = (tz[:m] - tx) / n          # per-positive structural component
        v01 = 1.0 - (tz[m:] - ty) / m    # per-negative structural component
        aucs.append(v10.mean()); V10.append(v10); V01.append(v01)
    S = np.cov(np.vstack(V10)) / m + np.cov(np.vstack(V01)) / n
    d = aucs[0] - aucs[1]; se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    z = d / se
    return aucs, d, se, z, 2 * stats.norm.sf(abs(z))

pr = {k: pd.read_csv(paths.results(d, "predictions_test.csv")) for k, d in
      [("ViT", "vit_opt"), ("FTT", "tabtransformer"), ("RF", "rf_baseline")]}
y = pr["ViT"]["y_true"].values
rng = np.random.default_rng(42)
idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
log("=== DeLong (rank-based) + paired bootstrap dAUC (B=2000, seed 42) ===")
for a, b in [("ViT", "FTT"), ("ViT", "RF"), ("FTT", "RF")]:
    pa, pb = pr[a]["y_prob"].values, pr[b]["y_prob"].values
    aucs, d, se, z, p = delong(y, pa, pb)
    bd = np.array([roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]) for i in idx if len(set(y[i])) == 2])
    lo, hi = np.percentile(bd, [2.5, 97.5])
    log(f"{a} vs {b}: dAUC={d:+.4f} SE={se:.4f} z={z:.3f} p={p:.3f} | bootstrap 95% CI [{lo:+.4f},{hi:+.4f}]")
# exact McNemar
for a, b in [("ViT", "FTT"), ("ViT", "RF"), ("FTT", "RF")]:
    ca, cb = pr[a]["y_pred"].values == y, pr[b]["y_pred"].values == y
    b_, c_ = int((ca & ~cb).sum()), int((~ca & cb).sum())
    log(f"McNemar exact {a} vs {b}: b={b_} c={c_} p_exact={stats.binomtest(b_, b_ + c_, 0.5).pvalue:.4f}")

# ---------- RF MDI + tree size ----------
rf = joblib.load(paths.results("rf_baseline", "model.joblib"))
pre = joblib.load(paths.results("rf_baseline", "preprocessor.joblib"))
try:
    names = list(pre.get_feature_names_out())
except Exception:
    names = [f"f{i}" for i in range(len(rf.feature_importances_))]
mdi = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
leaves = [e.get_n_leaves() for e in rf.estimators_]
rf_info = {"n_estimators": len(rf.estimators_), "total_leaves": int(sum(leaves)),
           "mean_leaves_per_tree": float(np.mean(leaves)), "max_depth_observed": int(max(e.get_depth() for e in rf.estimators_)),
           "params": {k: str(v) for k, v in rf.get_params().items()}, "mdi_per_input": mdi.round(4).to_dict()}
json.dump(rf_info, open(paths.results("rf_baseline", "rf_mdi_leaves.json"), "w"), indent=2)
log("\n=== RF tree size ==="); log(f"trees={rf_info['n_estimators']} total_leaves={rf_info['total_leaves']} mean_leaves={rf_info['mean_leaves_per_tree']:.1f}")
log("MDI top: " + ", ".join(f"{k}={v:.4f}" for k, v in list(rf_info["mdi_per_input"].items())[:19]))

# ---------- zonation shares ----------
z = np.load(paths.results("basin_predictions_stride4.npz"))
bins = [0, 0.15, 0.35, 0.65, 0.85, 1.0000001]
lab = ["Very Low", "Low", "Moderate", "High", "Very High"]
rows = []
for k, nm in [("vit", "ViT"), ("tab", "FTT"), ("rf", "RF")]:
    s = z[k]; s = s[np.isfinite(s)]
    h, _ = np.histogram(s, bins=bins)
    rows.append({"model": nm, "n": len(s), **{l: round(100 * c / len(s), 2) for l, c in zip(lab, h)}})
zdf = pd.DataFrame(rows); zdf.to_csv(paths.results("zonation_shares.csv"), index=False)
log("\n=== zonation (% of basin points) ==="); log(zdf.to_string(index=False))

# ---------- SCV pooled OOF ----------
log("\n=== SCV pooled OOF ===")
rows = []
for nm, d in [("ViT", "vit_spatial_cv"), ("FTT", "tabtransformer_spatial_cv"), ("RF", "rf_spatial_cv")]:
    folds = [pd.read_csv(paths.results(d, "folds", f"fold_{i:02d}", "predictions_test.csv")).assign(block=i) for i in range(5)]
    allp = pd.concat(folds)
    fa = []; facc = []
    for f in folds:
        acc = (f.y_pred == f.y_true).mean(); facc.append(acc)
        neg = f[f.y_true == 0]
        spec = (neg.y_pred == 0).mean() if len(neg) else np.nan
        auc = roc_auc_score(f.y_true, f.y_prob) if f.y_true.nunique() == 2 else np.nan
        if not np.isnan(auc): fa.append(auc)
        rows.append({"model": nm, "block": int(f.block.iloc[0]), "n": len(f), "n_pos": int(f.y_true.sum()),
                     "auc": auc, "acc": acc, "spec": spec, "tn": int(((f.y_pred == 0) & (f.y_true == 0)).sum()),
                     "fp": int(((f.y_pred == 1) & (f.y_true == 0)).sum())})
    pooled_auc = roc_auc_score(allp.y_true, allp.y_prob)
    pooled_acc = (allp.y_pred == allp.y_true).mean()
    rows.append({"model": nm, "block": "pooled", "n": len(allp), "n_pos": int(allp.y_true.sum()), "auc": pooled_auc,
                 "acc": pooled_acc, "spec": ((allp.y_pred == 0) & (allp.y_true == 0)).sum() / (allp.y_true == 0).sum()})
    rows.append({"model": nm, "block": "mean_bi3_sd1", "auc": np.mean(fa), "acc": np.std(fa, ddof=1)})
    rows.append({"model": nm, "block": "mean_acc5_sd1", "auc": np.mean(facc), "acc": np.std(facc, ddof=1)})
    log(f"{nm}: pooled OOF AUC={pooled_auc:.4f} acc={pooled_acc:.4f} ({int((allp.y_pred==allp.y_true).sum())}/{len(allp)}) | "
        f"fold AUC mean={np.mean(fa):.4f}±{np.std(fa,ddof=1):.4f} | fold acc mean={np.mean(facc):.4f}±{np.std(facc,ddof=1):.4f}")
sdf = pd.DataFrame(rows); sdf.to_csv(paths.results("scv_pooled_summary.csv"), index=False)
log(sdf[sdf.block.apply(lambda b: isinstance(b, int))].round(4).to_string(index=False))

with open(paths.results("audit_runs_log.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
