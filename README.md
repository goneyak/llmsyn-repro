# LLMSYN — Synthetic EHR Generation & Evaluation

![Offline regression tests](https://github.com/goneyak/llmsyn-repro/actions/workflows/offline-tests.yml/badge.svg)

A two-person reproduction study of LLMSYN, investigating how demographic prompt guidance affects the downstream utility and statistical fidelity of synthetic electronic health records (EHRs). We reconstructed the four-stage generation pipeline and evaluated three prompt variants on in-hospital mortality prediction and respiratory diagnosis classification.

**Georgia Tech · CSE 6250: Big Data Analytics in Healthcare · November 2025**  
Original study: [Hao, He & Ho (2024), LLMSYN](https://proceedings.mlr.press/v252/hao24a.html).

## Study at a glance

| Prompt variants | Prediction tasks | Utility repetitions |
| ---: | ---: | ---: |
| **3** | **2** | **10 seeds** |
| Full, prior, base | Mortality and respiratory diagnosis | Real-only, synthetic-only and augmentation |

The study examines the trade-off between demographic fidelity and downstream predictive utility across synthetic cohorts.

## Research question

How do demographic frequency targets and vocabulary constraints influence the predictive utility and distributional similarity of synthetic inpatient records?

| Variant | Demographic prompt guidance |
| --- | --- |
| `full` | Explicit demographic frequency targets, including a mortality-rate target |
| `prior` | Allowed demographic categories without frequency targets |
| `base` | No explicit demographic distributional priors |

In the current pipeline, all three variants share diagnosis- and procedure-code references. The `base` variant therefore serves as a demographic-prior baseline.

## My contribution

I led the quantitative evaluation of the synthetic cohorts, focusing on comparable inputs, downstream predictive utility, and marginal versus joint-distribution fidelity.

- Implemented preprocessing and constructed aggregate demographic and ICD-9 priors.
- Designed and ran utility, fidelity and ablation experiments.
- Produced statistical analyses and visualizations and wrote most of the final report.

My teammate led prompt design and execution across the four generation stages, validated synthetic outputs, and supported preprocessing checks, variant experiments and report writing. We jointly reviewed experimental design and interpreted results. Contributions follow Section 8 of the original team report.

## Key findings

The original experiments highlighted a distinction between matching individual distributions and preserving useful predictive signals or relationships among clinical codes.

- **Downstream utility:** across ten seeds, adding synthetic records did not consistently improve AUROC over real-only training. Accuracy alone was not a reliable indicator of discrimination.
- **Statistical fidelity:** the full-prior variant had a lower mean marginal KS statistic than the base variant under the original evaluation protocol, but higher MMD² for all three evaluated clinical-code pairs.
- **Reproduction:** we reconstructed the generation and evaluation workflow, with differences in sample size, prompts and grounding sources relative to the published study.

These are findings from the 2025 reproduction study. See [methodology and reproducibility](docs/research-integrity.md) for the historical evaluation protocol and later software verification.

## Architecture

```mermaid
flowchart TD
  A[Demographic prior guidance] --> B[Demographics]
  B --> C[Primary diagnosis]
  C --> D[Comorbidities]
  D --> E[Procedures]
  F[Shared code reference lists] --> C
  F --> D
  F --> E
  E --> G[Aligned synthetic cohorts]
  H[Authorized local reference cohort] --> I[Feature building]
  G --> I
  I --> J[Utility: Random Forest]
  G --> K[Fidelity: TVD / KS / MMD]
  H --> K
  J --> L[Separate rerun outputs]
  K --> L
```

| Evaluation dimension | Implementation |
| --- | --- |
| Utility | Random Forest classification for mortality and respiratory diagnoses; accuracy and AUROC |
| Experimental groups | REAL (real-only), FS (fully synthetic), DA (real plus synthetic augmentation); ten seeds |
| Marginal fidelity | Total Variation Distance (TVD) for nominal categories and Kolmogorov–Smirnov (KS) statistic for numeric/count features in the current implementation |
| Pairwise fidelity | Gaussian-kernel Maximum Mean Discrepancy (MMD²) over diagnosis, procedure and comorbidity code pairs; historical protocol |

## Engineering verification

The subsequent engineering work focuses on modular preprocessing and evaluation, consistent schemas, reproducible test execution, and separate rerun outputs. The offline regression and integration tests exercise the pipeline with synthetic fixtures and mocked API responses.

From the repository root, using Python 3.10:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\Scripts\activate`. For Conda, use `conda env create -f environment.yml` and `conda activate llmsyn`.

GitHub Actions runs the same suite. No LLM API key or patient data is required for software verification.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/generation/` | Staged LLM generation |
| `prompts/` | Prompt templates |
| `src/preprocessing/` | Prior construction and alignment |
| `src/evaluation/` | Feature building, utility and fidelity evaluation |
| `tests/` | Regression and integration tests |
| `docs/` | Evaluation methodology and local execution guides |

## Data availability

This research repository contains the implementation and evaluation framework. Patient-level data, historical experimental datasets and original evaluation outputs are not included.

Experiments involving MIMIC require authorized access and compliance with the applicable data use agreement and [PhysioNet guidance](https://physionet.org/news/post/llm-responsible-use/). The original numerical experiments have not been rerun with the current implementation; permissions for redistribution of team materials and research derivatives remain subject to review.

## Documentation

- [Local evaluation guide](docs/local-evaluation.md) — inputs, alignment and evaluation commands
- [Utility evaluation](docs/utility-evaluation-notes.md) — experimental design and methodological considerations
- [Fidelity evaluation](docs/fidelity-evaluation-notes.md) — statistical metrics and interpretation
- [Research scope and reproducibility](docs/research-integrity.md) — original study, engineering verification and data-use considerations

## References

- Hao, Y., He, H., & Ho, J. C. (2024). *LLMSYN: Generating Synthetic Electronic Health Records Without Patient-Level Data.* Proceedings of the 9th Machine Learning for Healthcare Conference, PMLR 252. [Publisher record](https://proceedings.mlr.press/v252/hao24a.html).
- *LLMSYN – Generating Synthetic Electronic Health Records Without Patient-Level Data* (2025). CSE 6250 two-person team reproduction project, Georgia Tech. Original report retained privately.
