# Data sources and licensing

## Sources

| Resource | Version used | Role |
| --- | --- | --- |
| ClinVar | 23 March 2025, GRCh38 | Variant records and clinical classifications |
| Ensembl VEP | 113, GRCh38 cache | Consequence and transcript annotations |
| dbNSFP | 5.1a, GRCh38 | Functional prediction, conservation and population-frequency annotations |

The small files under data/folds/ contain variant identities, labels and study fold assignments. They do not contain the full annotation feature matrices.

The processed feature tables, ClinVar VCF, VEP cache and dbNSFP database are excluded from both archives. The supporting materials include fitted model parameters, fold-specific preprocessing summaries, predictions, SHAP values and aggregate statistics. Database and score providers retain their respective rights. The software licence does not extend to external resources or confer rights to redistribute their contents.

Consult the [ClinVar release information](https://www.ncbi.nlm.nih.gov/clinvar/), [NCBI policies](https://www.ncbi.nlm.nih.gov/home/about/policies/), [Ensembl VEP documentation](https://www.ensembl.org/info/docs/tools/vep/index.html) and [dbNSFP terms](https://www.dbnsfp.org/license/). The analysis used the academic 5.1a release. Check the terms for that version and its component scores before reusing or redistributing derived materials.

## Software

The [MIT licence](LICENSE) applies to the authors' software. The model scripts implement the study's fixed training recipes. No pretrained predictor from the original publications is supplied.

The study uses the MVP network defined in [ShenLab/missense, code/models.py](https://github.com/ShenLab/missense/blob/0dda09cf841374e6a1fdff7c1c170daf95ebaeaa/code/models.py). We found no explicit software licence for that revision. Neither archive supplies that source or a copy of the network implementation. Obtain the source separately from its authors under terms that permit the intended use. Contact the authors if permission is unclear. The [MVP instructions](REPRODUCIBILITY.md#external-mvp-source) explain how to use a local copy with the archived weights.

## Interpretation

The records describe variants. Historical ClinVar classifications and descriptive VUS scores should not be used as current clinical recommendations.
