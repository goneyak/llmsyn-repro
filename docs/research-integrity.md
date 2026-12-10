# Research scope and reproducibility

## Original study and engineering work

This is a two-person reproduction of Hao, He & Ho (2024), completed for Georgia Tech CSE 6250 in November 2025. The original team experiments and subsequent engineering verification are distinct.

The engineering audit began from commit `0315d95d184a9b8af20a054c0987d5e14ad24f38` in the earlier research history. This code-focused edition was initialized with independent Git history. Historical cohorts, feature arrays, evaluation outputs, presentations and the original notebook are excluded from this edition and retained in the private research archive. No new LLM generation or original-data evaluation was performed in the engineering verification.

## Evidence and reproducibility

| Level | Scope | Status |
| --- | --- | --- |
| Software verification | Mock API contracts, fixture regression and isolated CLI integration tests | Covered by offline CI |
| Numerical reproduction | Original inputs, execution environment, model settings and comparison with archived metrics | Not independently verified under the current implementation |
| Methodological validation | Shared encoders, patient-level splits, appropriate categorical kernels and uncertainty analysis | Requires separate experiments |

The archived mortality results contain eight groups per seed, whereas the current runner generates seven. Historical categorical KS results predate the current TVD/KS distinction. The historical MMD protocol uses ordinal encodings and a biased estimator. The original notebook is outside the current CLI test scope. See the [utility notes](utility-evaluation-notes.md) and [fidelity notes](fidelity-evaluation-notes.md).

The dependency ranges support the current test environment rather than recreating the original dependency lockfile. Historical observations are descriptive research findings, not independently validated clinical performance. This project is a research prototype, not a clinical decision tool or evidence of de-identification.

## Data use and release scope

Keep restricted source data and derivatives in authorized local storage, outside public version control and unapproved external services. Consult the applicable data use agreement and [PhysioNet guidance](https://physionet.org/news/post/llm-responsible-use/) before processing or sharing research inputs and outputs.

The independent code-only history does not establish redistribution permission for shared code, prompt templates or research derivatives, or remove previously distributed copies. Redistribution clearance, historical exposure and archive retention permissions remain unverified. Software test success does not establish these permissions.

For further research, preserve the original results and separately version corrected analyses using authorized local inputs.
