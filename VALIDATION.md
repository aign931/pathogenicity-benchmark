# Validation summary

The scientific checks below were completed during the repository preparation on 13 November 2026. They used the archived manuscript inputs and results in the separate VARITY, MutScore and MVP environments. The file-verification instructions were added on 20 November 2026.

## Input data and folds

Five processed tables were rebuilt from the archived VEP outputs: the main cohort (519 variants), pooled PALB2 cohort (526), expert-panel subset (279), aligned main cohort (519) and descriptive VUS set (3,228). Variant identities, row order and binary labels where applicable matched the archived inputs. Numeric values for the 43 features agreed at relative and absolute tolerances of 1e-12, with missing values compared as missing.

All five labelled scenarios matched the fixed fold assignments and their required feature orders. The full panel uses 43 features for VARITY and 42 for each of MutScore and MVP, excluding each model's namesake score. The reduced panel contains 19 features.

## Preprocessing and saved models

Training-fold medians were checked for all 75 model/fold combinations across the five scenarios. The maximum absolute difference from the saved medians was 8.89e-16 or less. The 25 MVP preprocessing checks also passed for the saved scaler and training-background records.

All 15 saved models for the main cohort were reloaded. Predictions were compared with the archived held-out predictions in the same row order:

| Model | Folds checked | Largest absolute probability difference | Acceptance tolerance |
| --- | --- | --- | --- |
| VARITY | 5 | 2.85e-8 | < 1e-7 |
| MutScore | 5 | 0 | < 1e-12 |
| MVP | 5 | 2.77e-8 | < 1e-7 |

MVP scaler parameters also matched their tabular records within 1e-12. These checks concern saved-model loading and inference, not a new training run.

## Summaries and figures

The main-cohort model summary, supplementary figures, VUS summary and consolidated manuscript tables were regenerated from the saved results. The supplementary figure code checked the feature order, the 519-row SHAP alignment, correlations and grouped attribution against the archived calculations.

The current Python and R scripts passed syntax checks. The citation file passed schema validation. Installation on a fresh machine, retraining all 75 models and full external VEP re-annotation were not repeated for this repository preparation.

## File integrity

Run `python verify_package.py` after downloading the repository. The script checks the presence, byte count and SHA256 value of every file listed in SHA256SUMS.csv. The manifest covers the versioned repository files except itself; it includes the verification script. It does not cover separately held model outputs or external databases. Unlisted local files are ignored, so locally generated results do not cause a failure.

The verification script was tested with intact, modified and missing files, and malformed manifests. File integrity does not establish scientific validity. To examine the saved scientific outputs, use the commands in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

A separately deposited supporting archive needs its own manifest covering its actual contents. The same verifier accepts manifests with either size_bytes or bytes as the byte-count column; see [package_guide.md](package_guide.md).
