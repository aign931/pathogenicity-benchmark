# Files for the manuscript

Extract the software and supporting materials into separate directories. From the top level of the software directory, run the following before generating any new files.

    python verify_package.py
    python verify_package.py --root /path/to/supporting-materials

Each SHA256SUMS.csv covers the files in its own archive except the manifest itself. The verification script checks the size and SHA-256 digest of each listed file. [VALIDATION.md](VALIDATION.md) describes the scientific checks.

## Software

Use `src/` for the analyses, `config/` for feature order and annotation fields, `data/folds/` for the fixed splits and `environments/` for the separate package versions. The historical material in `legacy/` is excluded from the current workflow.

## Supporting materials

All paths below are relative to `supporting-materials/results/`.

| Path | Contents |
| --- | --- |
| full519/, reduced519/, palb2_526/, expert_panel/, leave_one_gene_out/ | Five evaluation scenarios, each with three model families and five folds |
| cohorts/ | Selection, cohort and fold counts |
| statistical_comparison/ | Bootstrap intervals and paired model comparisons |
| holdout/ | Historical 104-variant predictions and comparisons |
| vus/ | Per-fold probabilities and descriptive summaries |
| manuscript/ | Consolidated tables and Figures 1 and 2 |
| supplement/ | Feature order, correlations, rankings and Figures S1 and S2 |
| validation/ | Fold-level preprocessing checks across all scenarios |

Each scenario has `models/`, `preprocess/`, `predictions/`, `shap/`, `tables/` and `validation/`. The MVP files contain weights. The network is an external dependency.

## Local inputs

Neither archive contains the processed feature tables. Put authorised local copies in `$PB_DATA_DIR/processed/` or rebuild them using [the reproduction guide](REPRODUCIBILITY.md). That guide lists the inputs for each figure. [DATA_SOURCES.md](DATA_SOURCES.md) records source versions and terms.
