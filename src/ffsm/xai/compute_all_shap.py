# -*- coding: utf-8 -*-
"""
compute_all_shap.py - Comprehensive SHAP analysis for all 3 models:
1. Random Forest (TreeExplainer)
2. Vision Transformer (KernelExplainer)
3. TabTransformer (KernelExplainer)

Generates:
- results/xai_shap_all_models.csv
- results/shap_values_test.npz (per-point SHAP values of the three models on the test split)

Needs the trained runs results/{vit_opt,tabtransformer,rf_baseline}.

    python -m ffsm.xai.compute_all_shap
"""

import numpy as np
import pandas as pd
import joblib
import shap

from ffsm import paths
from ffsm.xai import xai_common

# 1. Load data & contexts
print("Loading contexts...")
vit_ctx = xai_common.load_context('vit', paths.results('vit_opt'))
tab_ctx = xai_common.load_context('tabtransformer', paths.results('tabtransformer'))

rf_model = joblib.load(paths.results('rf_baseline', 'model.joblib'))

X_test = vit_ctx.X_test
y_test = vit_ctx.y_test
feature_names = vit_ctx.feature_names
raw_features = vit_ctx.raw_features

# Mapping 19 encoded features to raw features
def map_features(feat_names):
    mapping = []
    for f in feat_names:
        body = f.split('__', 1)[1] if '__' in f else f
        if 'lithology' in body:
            mapping.append('Lithology')
        elif 'LULC' in body:
            mapping.append('LULC')
        elif 'DEM' in body:
            mapping.append('DEM (Elevation)')
        elif 'Hdistance' in body:
            mapping.append('Distance to Channel')
        elif 'rainfall' in body:
            mapping.append('Rainfall Proxy')
        elif 'Slope' in body:
            mapping.append('Slope Gradient')
        elif 'NDVI' in body:
            mapping.append('NDVI')
        elif 'TPI' in body:
            mapping.append('TPI')
        elif 'TWI' in body:
            mapping.append('TWI')
        elif 'STI' in body:
            mapping.append('STI')
        elif 'HillShade' in body:
            mapping.append('Hillshade')
        elif 'Aspect' in body:
            mapping.append('Aspect')
        elif 'Curvature' in body:
            mapping.append('Plan Curvature')
        else:
            mapping.append(body)
    return mapping

feat_mapped = map_features(feature_names)

# Readable names of the 19 model inputs (stored with the per-point SHAP values)
pretty_19 = [
    # Class codes from Correct_features/lithology_raster.tif.vat.dbf (USGS geo7_2ag GLG) and
    # LULC1.tif.vat.dbf with the factor-map legend (Esri 10 m land cover)
    'Lithology: Tertiary 1', 'Lithology: Cretaceous 2', 'Lithology: Lower Cretaceous 3',
    'LULC: Trees 2', 'LULC: Crops 5', 'LULC: Built area 7',
    'LULC: Bare ground 8', 'LULC: Scrub 11',
    'TPI', 'STI', 'TWI', 'Slope Gradient', 'Hillshade',
    'Distance to Channel', 'Plan Curvature', 'Aspect', 'NDVI',
    'Rainfall Proxy', 'DEM (Elevation)'
]

# -------------------------------------------------------------
# SHAP Computation
# -------------------------------------------------------------
print("\n--- 1. Computing SHAP for Random Forest (TreeExplainer) ---")
rf_explainer = shap.TreeExplainer(rf_model)
rf_shap_raw = rf_explainer.shap_values(X_test)
if isinstance(rf_shap_raw, list):
    rf_shap_vals = rf_shap_raw[1]  # positive class: flood
else:
    rf_shap_vals = rf_shap_raw[:, :, 1] if rf_shap_raw.ndim == 3 else rf_shap_raw
print("RF SHAP shape:", rf_shap_vals.shape)

print("\n--- 2. Computing SHAP for Vision Transformer (KernelExplainer) ---")
p_vit = xai_common.probability_fn(vit_ctx)
bg_vit = shap.kmeans(vit_ctx.X_train, 20)
vit_explainer = shap.KernelExplainer(p_vit, bg_vit)
vit_shap_raw = vit_explainer.shap_values(X_test, nsamples=100, silent=True)
if isinstance(vit_shap_raw, list):
    vit_shap_vals = vit_shap_raw[-1]
else:
    vit_shap_vals = vit_shap_raw
print("ViT SHAP shape:", vit_shap_vals.shape)

print("\n--- 3. Computing SHAP for TabTransformer (KernelExplainer) ---")
p_tab = xai_common.probability_fn(tab_ctx)
bg_tab = shap.kmeans(tab_ctx.X_train, 20)
tab_explainer = shap.KernelExplainer(p_tab, bg_tab)
tab_shap_raw = tab_explainer.shap_values(X_test, nsamples=100, silent=True)
if isinstance(tab_shap_raw, list):
    tab_shap_vals = tab_shap_raw[-1]
else:
    tab_shap_vals = tab_shap_raw
print("TabTransformer SHAP shape:", tab_shap_vals.shape)

# Keep the per-point SHAP values of the three models
np.savez_compressed(paths.results('shap_values_test.npz'), X_test=X_test, feature_names=np.array(pretty_19),
                    vit=vit_shap_vals, ftt=tab_shap_vals, rf=rf_shap_vals)

# Aggregate to raw features
def aggregate_shap(shap_matrix, mapping):
    abs_matrix = np.abs(shap_matrix)
    df = pd.DataFrame(abs_matrix, columns=mapping)
    # sum columns with same name
    agg_df = df.groupby(df.columns, axis=1).sum()
    mean_abs = agg_df.mean(axis=0)
    return mean_abs

rf_mean_abs = aggregate_shap(rf_shap_vals, feat_mapped)
vit_mean_abs = aggregate_shap(vit_shap_vals, feat_mapped)
tab_mean_abs = aggregate_shap(tab_shap_vals, feat_mapped)

# Combined DataFrame
all_features = sorted(list(set(feat_mapped)))
shap_df = pd.DataFrame({
    'Feature': all_features,
    'ViT_SHAP': [vit_mean_abs.get(f, 0.0) for f in all_features],
    'TabTransformer_SHAP': [tab_mean_abs.get(f, 0.0) for f in all_features],
    'RandomForest_SHAP': [rf_mean_abs.get(f, 0.0) for f in all_features]
})

shap_df['Mean_All'] = (shap_df['ViT_SHAP'] + shap_df['TabTransformer_SHAP'] + shap_df['RandomForest_SHAP']) / 3.0
shap_df = shap_df.sort_values('Mean_All', ascending=False).reset_index(drop=True)
shap_df.to_csv(paths.results('xai_shap_all_models.csv'), index=False)
print("\n--- SHAP Summary Table (Top Factors) ---")
print(shap_df.to_string())

print("\nSHAP values and summary table written to results/.")
