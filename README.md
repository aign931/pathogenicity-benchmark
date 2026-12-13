# Pathogenicity Benchmark

Study-specific VARITY, MutScore and MVP models were evaluated on shared folds for 519 missense variants in five breast cancer-associated genes. The analyses examine attribution stability, a reduced panel, a pooled PALB2 cohort, an expert-panel subset and leave-one-gene-out performance. The VUS scores are descriptive.

## What to download

The **software archive** is a snapshot of this repository. The **supporting materials** are a separate download with fitted models, preprocessing objects, predictions, SHAP values, statistical results, figures and validation tables. See the [file guide](package_guide.md).

| Directory in the software archive | Contents |
| --- | --- |
| src/ | Cohort preparation, model fitting, SHAP analysis, statistics and figures |
| data/folds/ | Fixed fold assignments, variant identifiers and labels |
| config/ | Feature orders and VEP annotation fields |
| environments/ | Separate VARITY, MutScore and MVP package versions, plus R session information |
| legacy/2025_holdout_analysis/ | Historical work only. These notebooks do not reproduce the manuscript. |

## Reproducing a result

The [reproduction guide](REPRODUCIBILITY.md) gives the commands for three starting points.

1. **Saved outputs.** Check each download with `python verify_package.py` and the appropriate archive root. The saved tables suffice for both main figures and the S1 heatmap. Recomputing correlations or redrawing the coloured SHAP distributions in S2 requires the processed main-cohort features.
2. **Processed inputs.** Supply the processed tables and use the fixed folds to rerun the study recipes in three separate environments. Fitting MVP or loading its weights also requires the [pinned external network source](REPRODUCIBILITY.md#external-mvp-source).
3. **Source annotations.** Rebuild the tables from the March 2025 ClinVar release with VEP 113 and dbNSFP 5.1a. Obtain the external resources under their respective terms.

The two archives exclude the processed feature tables and external resources. See [data sources and licensing](DATA_SOURCES.md) and the [validation summary](VALIDATION.md).

## Interpretation and citation

The study used retrained adaptations of the three model families. Model recipes and the feature panel were fixed before the shared-fold analyses. SHAP output units differ across families. The VUS analysis provides no clinical validation.

Author details are in [CITATION.cff](CITATION.cff). Cite the version-specific software record for the code and the separate supporting-materials record when using saved results.
