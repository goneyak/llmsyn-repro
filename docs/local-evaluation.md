# Local evaluation guide

Run commands from the repository root using authorized local inputs. For data-use requirements and reproduction scope, see [research scope and reproducibility](research-integrity.md).

Use existing cohorts for evaluation in a separate working copy. Alignment and feature-building can overwrite intermediate files, so back up any original artifacts first. The metric CLIs write to separate rerun directories.

## Local inputs

- Existing synthetic cohorts for alignment: `outputs/synthetic/syn_full.csv`, `outputs/synthetic/syn_prior.csv`, `outputs/synthetic/syn_base.csv`.
- Local priors for optional generation (rebuild with `python src/preprocessing/build_priors.py` for authorized local analysis):
   - `data/priors/top100_icd9.csv`
   - `data/priors/prior.json`
- Required for generation:
   - `data/input/D_ICD_PROCEDURES.csv` (MIMIC procedure dictionary)
- Optional, needed only to rebuild priors:
   - `data/input/ADMISSIONS.csv`
   - `data/input/PATIENTS.csv`
   - `data/input/DIAGNOSES_ICD.csv`
   - `data/input/D_ICD_DIAGNOSES.csv`
- Required for rebuilding the real-data features and running fidelity:
   - `data/input/real_mimic.csv` (user-prepared flat MIMIC extract)

## Optional new generation (not required for evaluation)

The external API entrypoint is disabled by default. Do not transmit credentialed MIMIC data or restricted derivatives to an external API. For independently cleared inputs only, the implementation uses the OpenAI Responses API (`gpt-5.1`, medium reasoning effort) and requires `OPENAI_API_KEY` and the explicit `LLMSYN_EXTERNAL_INPUTS_CLEARED=1` gate for independently cleared inputs. The gate does not confer authorization. Run any authorized generation experiment in a separate working copy; the script writes to `outputs/synthetic/syn_*.csv` and may replace those files. Local LLM generation is not implemented. Do not regenerate the archived cohorts to reproduce their historical evaluation.

## Alignment (optional for existing processed cohorts)

This command aligns available synthetic cohorts and the local real-data extract to a shared schema. It may rewrite processed CSVs.

```bash
python src/preprocessing/align_input_data.py
```

Expected output files:

- `data/processed/syn_full.csv`
- `data/processed/syn_prior.csv`
- `data/processed/syn_base.csv`
- `data/processed/real_mimic.csv` (only if `data/input/real_mimic.csv` is present)

## Utility Evaluation

Build feature arrays from aligned cohorts. If authorized precomputed arrays are already available, reuse them instead of rebuilding.

```bash
python src/evaluation/build_features_mortality.py --input data/processed/real_mimic.csv --out-prefix outputs/eval/real_mortality
python src/evaluation/build_features_mortality.py --input data/processed/syn_full.csv --out-prefix outputs/eval/syn_full_mortality
python src/evaluation/build_features_mortality.py --input data/processed/syn_prior.csv --out-prefix outputs/eval/syn_prior_mortality
python src/evaluation/build_features_mortality.py --input data/processed/syn_base.csv --out-prefix outputs/eval/syn_base_mortality

python src/evaluation/build_features_respiratory.py --input data/processed/real_mimic.csv --out-prefix outputs/eval/real_resp
python src/evaluation/build_features_respiratory.py --input data/processed/syn_full.csv --out-prefix outputs/eval/syn_full_resp
python src/evaluation/build_features_respiratory.py --input data/processed/syn_prior.csv --out-prefix outputs/eval/syn_prior_resp
python src/evaluation/build_features_respiratory.py --input data/processed/syn_base.csv --out-prefix outputs/eval/syn_base_resp
```

Then run utility metrics (new runs are written to `outputs/eval/reruns/legacy/` by default; the historical result files are preserved):

```bash
python src/evaluation/eval_mortality.py
python src/evaluation/eval_utility_respiratory.py
```

## Fidelity Evaluation

Fidelity metrics compare synthetic distributions against the real dataset. New runs write to `outputs/eval/reruns/legacy/` by default; archived results are not overwritten. See [fidelity evaluation notes](fidelity-evaluation-notes.md).
- **Categorical features** (LANGUAGE, RELIGION, MARITAL_STATUS, ETHNICITY, INSURANCE, HOSPITAL_EXPIRE_FLAG, MAIN_DIAGNOSIS): **Total Variation Distance (TVD)**.
  TVD ∈ [0, 1]; lower is better.  KS is not used for nominal variables because its result depends on the arbitrary integer encoding order.
- **Numeric/count features** (AGE, OTHER_ICD_COUNT, PROCEDURE_COUNT): **Kolmogorov–Smirnov statistic**.

Output schema for `fidelity_ks.csv`:
`dataset, feature, metric_type (TVD|KS), stat, pvalue`

```bash
python src/evaluation/fidelity_ks.py \
   --real-path data/processed/real_mimic.csv \
   --dataset syn_full=data/processed/syn_full.csv \
   --dataset syn_base=data/processed/syn_base.csv \
   --dataset syn_prior=data/processed/syn_prior.csv

python src/evaluation/fidelity_mmd.py \
   --real-path data/processed/real_mimic.csv \
   --dataset syn_full=data/processed/syn_full.csv \
   --dataset syn_base=data/processed/syn_base.csv \
   --dataset syn_prior=data/processed/syn_prior.csv \
   --sample-size 5000
```

