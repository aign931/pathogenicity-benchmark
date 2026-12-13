# Reproducing the analyses

Run commands from the repository root. Python scripts read local inputs from data/ and write results to results/. To use other locations, set PB_DATA_DIR and PB_RESULTS_DIR. Fold assignments always come from data/folds/.

## Environments

| Model | Python | Main packages |
| --- | --- | --- |
| VARITY | 3.7.2 | XGBoost 0.90, scikit-learn 0.20.2, SHAP 0.34.0 |
| MutScore | 3.12.3 | scikit-learn 1.6.1, SHAP 0.47.2 |
| MVP | 3.7.16 | TensorFlow 1.15.0, Keras 2.2.4, SHAP 0.42.1 |

Package versions are listed separately in environments/varity/, environments/mutscore/ and environments/mvp/. Install each requirements.txt in its matching Python environment; do not combine them. Historical packages may require a compatible Linux distribution. Installation on a fresh machine has not been tested. Statistical comparisons use pROC 1.18.5; the R session information is in environments/statistics/.

In the examples below, VARITY_PY, MUTSCORE_PY and MVP_PY refer to the respective Python executables:

    export VARITY_PY=/path/to/varity/bin/python
    export MUTSCORE_PY=/path/to/mutscore/bin/python
    export MVP_PY=/path/to/mvp/bin/python

Data preparation and summaries use the MutScore environment.

## 1. Verify files and use saved outputs

Use Python 3.7 or later to check each extracted archive. No analysis packages are needed. Work on a fresh copy of the results so regenerated files leave the verified originals intact.

    export SUPPORT=/path/to/supporting-materials
    python verify_package.py
    python verify_package.py --root "$SUPPORT"
    export WORK="$(mktemp -d)"
    export PB_DATA_DIR="$WORK/data"
    export PB_RESULTS_DIR="$WORK/results"
    mkdir -p "$PB_DATA_DIR/processed"
    cp -R "$SUPPORT/results" "$PB_RESULTS_DIR"

A nonzero exit code indicates a verification error. See [VALIDATION.md](VALIDATION.md) for the scope of these checks. Load serialised models only from a trusted source.

| Task | Inputs in the supporting materials | Additional input |
| --- | --- | --- |
| Figures 1 and 2 | Scenario summaries, statistical comparisons and VUS summaries | None |
| Figure S1, saved heatmap | `full519/tables/common_feature_spearman_correlation.csv` and `correlation_groups.csv` | None |
| Recompute S1 and redraw S2 | Saved correlations and groups, held-out SHAP matrices and fold medians | `processed/canonical519.csv` for correlations and feature colours |
| Rebuild scenario summaries and groups | Fold predictions, metrics, SHAP values and importance tables | Corresponding processed scenario table |
| Recalculate statistical comparisons or descriptive VUS summaries | Out-of-fold probabilities or saved VUS scores | None |

Redraw both main figures and S1 without processed features, model weights or the external MVP source.

    "$MUTSCORE_PY" src/collect_results.py
    "$MUTSCORE_PY" src/plot_supplement.py --saved-s1

To recalculate statistical comparisons and VUS summaries from the archived predictions, run the following. Rerun `collect_results.py` afterwards to refresh the consolidated results.

    Rscript src/compare_models.R "$PB_RESULTS_DIR" 5000
    "$MUTSCORE_PY" src/summarize_vus.py
    cp "$PB_RESULTS_DIR/holdout/holdout_predictions.csv" "$PB_DATA_DIR/processed/"
    Rscript src/compare_holdout.R

For S2, first obtain the processed main-cohort table under the applicable terms or rebuild it as in section 3. Place it at `$PB_DATA_DIR/processed/canonical519.csv`. The next command checks the recomputed correlations and group membership against the saved tables and draws both supplementary figures.

    "$MUTSCORE_PY" src/plot_supplement.py

With the corresponding processed inputs, `"$MUTSCORE_PY" src/summarize_models.py --scenario full519` regenerates the main-cohort summaries from the saved model outputs. Substitute any other scenario name from section 2 for the remaining analyses.

## External MVP source

Only MVP training and inference require this step. See [source terms](DATA_SOURCES.md) before using the external implementation. Obtain the unmodified [code/models.py](https://github.com/ShenLab/missense/blob/0dda09cf841374e6a1fdff7c1c170daf95ebaeaa/code/models.py) from ShenLab/missense at revision `0dda09cf841374e6a1fdff7c1c170daf95ebaeaa`. Save the raw Python file outside the software directory. Use the MVP environment with Python 3.7.16, TensorFlow 1.15.0 and Keras 2.2.4.

    export PB_MVP_SOURCE=/absolute/path/to/missense/code/models.py
    "$MVP_PY" -c 'import sys; sys.path.insert(0, "src"); from mvp_source import load_mvp; print(load_mvp().__name__)'

The check should print `CNN_Model`. The loader checks the pinned file before execution. It converts Python 2 print syntax, omits an optional notebook display import and maps the Keras 1 sum merge to Keras 2 addition in memory. It leaves the external file unchanged. The study uses 42 inputs for full-panel MVP and 19 for the reduced panel. For inference, use the matching fold weights, medians and scaler from the supporting materials.

## 2. Start from processed inputs

Obtain the processed annotation tables under the source terms described in DATA_SOURCES.md and place them as follows. When PB_DATA_DIR is set, replace the leading data/ with that directory. Use a fresh results directory for retraining.

| Local file | Contents |
| --- | --- |
| data/processed/canonical519.csv | Main cohort, before median imputation |
| data/processed/pooled526.csv | Main cohort plus seven PALB2 variants |
| data/processed/expert_panel.csv | Expert-panel subset, 279 variants |
| data/processed/canonical519_aligned.csv | Main cohort with metadata aligned for gene-held-out analysis |
| data/processed/vus.csv | Aligned VUS features, without binary labels |

The first four tables are required for the five labelled scenarios. The VUS table is needed only for the descriptive VUS analysis. Keep missing feature values: training scripts fit medians separately within each outer-training fold.

| Scenario | Data | Fold file |
| --- | --- | --- |
| full519 | canonical519.csv | main.csv |
| reduced519 | canonical519.csv; 19-feature panel | main.csv |
| palb2_526 | pooled526.csv | palb2.csv |
| expert_panel | expert_panel.csv | expert_panel.csv |
| leave_one_gene_out | canonical519_aligned.csv | leave_one_gene_out.csv |

After configuring the external MVP source, fit the three model families and summarise each scenario. If starting here, set PB_DATA_DIR to the directory containing processed/ and PB_RESULTS_DIR to your new results directory.

    for scenario in full519 reduced519 palb2_526 expert_panel leave_one_gene_out; do
      "$VARITY_PY" src/train_varity.py --scenario "$scenario"
      "$MUTSCORE_PY" src/train_mutscore.py --scenario "$scenario"
      "$MVP_PY" src/train_mvp.py --scenario "$scenario"
      "$MUTSCORE_PY" src/summarize_models.py --scenario "$scenario"
    done
    Rscript src/compare_models.R "$PB_RESULTS_DIR" 5000
    "$MUTSCORE_PY" src/plot_supplement.py

This fits 75 models with the study's fixed recipes. It does not repeat feature selection or hyperparameter tuning.

For VUS, use the five saved full519 models from each family:

    "$VARITY_PY" src/predict_vus.py --model VARITY
    "$MUTSCORE_PY" src/predict_vus.py --model MutScore
    "$MVP_PY" src/predict_vus.py --model MVP
    "$MUTSCORE_PY" src/summarize_vus.py

Once the five labelled scenarios, statistical comparisons and VUS summaries are available:

    "$MUTSCORE_PY" src/collect_results.py

The earlier 104-variant holdout comparison can be recalculated separately with src/compare_holdout.R, using data/processed/holdout_predictions.csv.

## 3. Start from source annotations

Full re-annotation requires the ClinVar release of 23 March 2025, VEP 113 with the GRCh38 cache, and dbNSFP 5.1a GRCh38 with its matching index. Obtain them from their providers under the applicable terms. These resources are not included in this repository.

Use the same PB_DATA_DIR throughout. Put the ClinVar source at `$PB_DATA_DIR/raw/clinvar_20250323.vcf.gz`. The first script writes the five-gene and PALB2 candidate VCFs. The second prepares the VUS candidates.

    "$MUTSCORE_PY" src/prepare_palb2.py
    "$MUTSCORE_PY" src/prepare_vus.py

Set VEP_IMAGE to the name of a Docker image containing VEP 113 with the dbNSFP plugin installed in `/plugins`. Set VEP_RESOURCES to the directory containing `homo_sapiens/113_GRCh38/`, `dbnsfp/dbNSFP5.1a_grch38.gz` and its matching `.tbi` index. The annotation script reads the field list from `config/vep_fields.json`. Use a fresh output location for each run.

    raw="$PB_DATA_DIR/raw"
    annotate_candidates() {
      "$MUTSCORE_PY" src/annotate.py --resources "$VEP_RESOURCES" --image "$VEP_IMAGE" --input "$raw/$1" --output "$raw/$2"
    }
    annotate_candidates clinvar_bc_variants_for_vep.vcf clinvar_bc_annotated_canonical.txt
    annotate_candidates clinvar_palb2_binary_breast_snv_for_vep.vcf clinvar_palb2_annotated_canonical.txt
    annotate_candidates clinvar_5gene_vus_breast_snv_for_vep.vcf clinvar_5gene_vus_annotated_canonical.txt

Then prepare the labelled cohorts:

    "$MUTSCORE_PY" src/process_annotations.py
    "$MUTSCORE_PY" src/prepare_cohorts.py

The fixed fold files in data/folds/ remain the manuscript assignments. Additional fold and cohort tables written by prepare_cohorts.py are intermediate outputs.

For VUS, use data/raw/clinvar_5gene_vus_breast_snv_for_vep.vcf and data/raw/clinvar_5gene_vus_annotated_canonical.txt:

    "$MUTSCORE_PY" src/process_vus.py
    "$MUTSCORE_PY" src/align_vus.py

Expected cohort sizes are 519 main variants, 526 pooled variants, 279 expert-panel variants and 3,228 eligible VUS. Source-version changes may change eligibility and annotations; they would constitute a new analysis.
