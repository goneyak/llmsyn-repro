# Research integrity and reproducibility scope

## Baseline and preservation

The engineering audit began from commit `0315d95d184a9b8af20a054c0987d5e14ad24f38`. The earlier refactor retained historical artifacts; this code-focused checkout excludes cohort CSVs, feature arrays, evaluation outputs, presentations and the legacy notebook. Identical historical files are retained in the private research archive. Prompt templates remain; no new permission to redistribute shared code is inferred. No new LLM generation or original-data evaluation was performed. Real patient-level arrays and two source-derived prior files were removed from the current tree as a precautionary governance measure; this is not a history purge or a provenance finding.

## Three levels of evidence

| Level | Evidence | Status |
| --- | --- | --- |
| Software verification | Mock/API contract tests, fixture regression tests, isolated evaluation CLI integration | Covered by offline CI |
| Historical numerical reproduction | Re-execution using authorized original inputs, exact experiment versions and settings, comparison against archived metrics | Not independently verified |
| Methodological validation | Corrected encoders and patient-level splits, suitable categorical kernels, uncertainty analysis, independent validation | Not performed |

The current implementation is not a claim about the exact code/model versions used in the original research. In particular, the archived mortality CSV has eight groups per seed while the current runner has seven, and archived KS results predate the TVD/KS split. The historical MMD has the limitations documented in [fidelity notes](fidelity-evaluation-notes.md). The legacy notebook is retained privately, not executed or certified by the CLI tests. Neither historical accuracy nor AUROC should be presented as clinically validated performance.

## Release checklist (outstanding)

- Confirm the provenance and redistribution permissions of every dataset, derivative, notebook and presentation.
- Review historical commits and externally accessible copies for restricted artifacts; repository privacy alone is insufficient.
- Keep authorized source data and restricted derivatives outside public version control; do not send them to unapproved services.
- Obtain the original execution environment and experiment metadata before claiming numerical reproduction.
- Conduct corrected analyses in a separate versioned study; preserve the archived results unchanged.
- Treat the repository as a research prototype, not a clinical system or a guarantee of de-identification.

