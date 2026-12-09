# LLMSYN — Synthetic EHR Generation & Evaluation

![Offline regression tests](https://github.com/goneyak/llmsyn-repro/actions/workflows/offline-tests.yml/badge.svg)

An independent, two-person reproduction study of the LLMSYN framework, examining how demographic prompt guidance affects synthetic electronic health record (EHR) utility and statistical fidelity. We reconstructed the four-stage generation pipeline and evaluated three prompt variants on mortality prediction and respiratory phenotyping.

**Georgia Tech · CSE 6250: Big Data Analytics in Healthcare · November 2025**  
Original study: [Hao, He & Ho (2024), LLMSYN](https://proceedings.mlr.press/v252/hao24a.html).

## My contribution

I focused on the quantitative evaluation of the synthetic cohorts: how to construct comparable inputs, measure downstream utility, and distinguish marginal from joint-distribution fidelity.

- Implemented the preprocessing pipeline and constructed aggregate demographic and ICD-9 priors.
- Designed and ran the utility, fidelity and ablation experiments.
- Produced the statistical analyses and visualizations and wrote most of the final report.

This was a team reproduction project, not the original LLMSYN research. My teammate led prompt design and execution across the four generation stages, validated synthetic outputs, and supported preprocessing checks, variant tests and report writing. We jointly reviewed experiment design and interpreted the results. The attribution follows Section 8 of our original final report (retained privately).

The current repository also contains later engineering verification and refactoring, distinct from the original team experiments. Archived numerical results have not been independently reproduced under the current implementation.

## What we learned

The historical reproduction exposes an important distinction: matching individual demographic distributions does not guarantee useful predictive signals or realistic relationships among diagnosis and procedure codes.

- **Downstream utility:** in the archived ten-seed experiments, adding synthetic records did not consistently improve AUROC over real-only training. High accuracy alone was not a reliable indicator of discrimination.
- **Statistical fidelity:** the full-prior variant had a lower historical mean marginal KS statistic than the base variant, but higher MMD² for all three evaluated diagnosis/procedure/comorbidity pairs. Marginal and joint fidelity told different stories.
- **Reproduction scope:** the staged pipeline and evaluation workflow were reconstructed, but differences in sample size, prompts and grounding sources prevent a claim of exact numerical replication.

These are qualitative historical observations from the privately retained team report and evaluation summary, not new measurements or cleared distributable data. The historical categorical KS/MMD encoding and potential utility split leakage limit interpretation. The current implementation separates nominal TVD from numeric KS; corrected historical metrics have not been measured.

## Research question

How do explicit demographic frequency targets and vocabulary constraints affect the downstream usefulness and distributional similarity of synthetic inpatient records?

| Variant | Demographic prompt guidance |
| --- | --- |
| `full` | Explicit demographic frequency targets, including a mortality-rate target |
| `prior` | Allowed demographic categories without frequency targets |
| `base` | No explicit demographic distributional priors |

The current generation script passes the same diagnosis-code and procedure-code reference lists to later stages for all three variants. Thus `base` is a **demographic-prior baseline**, not a completely knowledge-free control. The archived cohorts are preserved; the current script is not evidence that every historical generation setting was identical.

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
| Utility | In-hospital mortality and respiratory diagnosis classification; accuracy and AUROC |
| Experimental groups | Real-only (REAL), fully synthetic (FS), real plus synthetic augmentation (DA); ten seeds |
| Marginal fidelity | TVD for nominal categories, KS for numeric/count features in the current implementation |
| Pairwise fidelity | Historical Gaussian-kernel MMD² over coded diagnosis/procedure/comorbidity pairs |

## Verify without an LLM or patient data

From the repository root, use Python 3.10:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

On Windows, activate with `.venv\\Scripts\\activate` instead. A Conda option is available with `conda env create -f environment.yml` and `conda activate llmsyn`.

The tests use invented fixtures and mock API responses. The integration test runs the actual alignment, feature builders, utility and fidelity CLI entrypoints in a temporary workspace, verifying schemas, labels, experiment counts, metric ranges and protection of archived evaluation outputs. GitHub Actions runs the same suite. No API key or credentialed dataset is needed.

The dependency ranges describe the supported test environment, not a lockfile from the original experiment. Passing this suite establishes software execution on fixtures, not reproduction of historical research values.

## Historical results and interpretation

The historical evaluation files and report are preserved privately without recomputation. Read these alongside the methodological notes below.

- The archived mortality results include an additional REAL-match row that is not generated by the current CLI.
- The archived `fidelity_ks.csv` uses the historical KS-on-encoded-categories schema; the current script emits TVD for nominal variables and KS for numeric variables. They are not interchangeable.
- The historical MMD uses ordinal category encodings and a biased (V-statistic) estimator. It does not establish clinical realism, privacy or joint-distribution fidelity in general.
- The legacy utility experiment has category-encoding and potential split-leakage limitations. Historical metrics are descriptive, not proof of generalization or an augmentation benefit.

See [utility methodology](docs/utility-evaluation-notes.md), [fidelity methodology](docs/fidelity-evaluation-notes.md) and [research integrity and reproduction scope](docs/research-integrity.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/generation/` | Staged LLM workflow |
| `prompts/` | Original prompt templates |
| `src/preprocessing/` | Prior construction and alignment |
| `src/evaluation/` | Feature building, utility and fidelity evaluation |
| `tests/` | Mock, regression and integration tests |
| `docs/` | Methodology and research integrity notes |
| Local `outputs/` | Generated results; not distributed in this checkout |

## References

- Hao, Y., He, H., & Ho, J. C. (2024). *LLMSYN: Generating Synthetic Electronic Health Records Without Patient-Level Data.* Proceedings of the 9th Machine Learning for Healthcare Conference, PMLR 252. [Publisher record](https://proceedings.mlr.press/v252/hao24a.html).
- *LLMSYN – Generating Synthetic Electronic Health Records Without Patient-Level Data* (2025). CSE 6250 two-person team reproduction project, Georgia Tech. Original report retained privately.

## Data governance

This retrospective research artifact is not a clinical decision tool or a privacy guarantee. Raw MIMIC inputs and potentially restricted derivatives must remain in authorized local storage. This code-focused checkout excludes historical cohorts, feature arrays, evaluation artifacts, reports and the legacy notebook. The original research files are retained in the private research archive. This edition was initialized with an independent Git history and excludes the archived data and research outputs. That separation does not establish redistribution clearance or remove previously distributed copies. Historical exposure and archive retention permissions still require review. Review the applicable data use agreement and [PhysioNet guidance](https://physionet.org/news/post/llm-responsible-use/) before processing, transferring or distributing data. Do not interpret repository visibility, the presence of synthetic cohorts or aggregate metrics, or CI success as permission to publish those artifacts. Public-release clearance and historical exposure review are outstanding.

## Run on authorized local data

The [local evaluation guide](docs/local-evaluation.md) contains the complete input inventory, generation restrictions, alignment, utility and fidelity commands. Use a separate working copy; the offline verification above is sufficient to test the software without credentials or patient data.

## Project status

- Software verification: offline regression and integration tests.
- Original artifacts: preserved privately, not regenerated or recalculated.
- Historical numerical reproduction and methodological corrections: not completed.
- Data release review: not completed.

