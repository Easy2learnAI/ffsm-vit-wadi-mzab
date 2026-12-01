"""ffsm - flash flood susceptibility mapping with a Vision Transformer,
a Feature-Token Transformer (TabTransformer) and a Random Forest baseline
(Wadi M'Zab, Ghardaia, Algeria).

Sub-packages
------------
preprocessing  fixed train/test split, factor screening (IGR, Spearman, VIF)
models         ViT, TabTransformer/FTT and Random Forest training scripts
validation     spatial cross-validation (KMeans blocks and grid blocks)
xai            permutation importance and SHAP
evaluation     DeLong / McNemar / bootstrap tests and audit summaries
mapping        basin-wide susceptibility scores and classes

Every module that has a command-line interface is run with
``python -m ffsm.<sub-package>.<module>`` from the repository root.
"""
