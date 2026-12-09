# Utility evaluation: historical protocol and known limitations

The archived CSVs and report, retained privately, represent the original experiment. This refactor does not recompute them or regenerate synthetic cohorts. New utility runs write to outputs/eval/reruns/legacy by default.

## Methodological review (not applied)

- Each cohort independently fits pandas categorical codes. Identical numerical feature values can represent different categories in different cohorts. A shared train-fitted encoder with explicit unknown handling is needed for a corrected experiment.
- The fallback in the legacy split samples from the entire real cohort if the remaining class-stratified sample is too small. It can overlap with training or repeat test rows. Warnings now expose this behavior, without changing the historical split.
- Patient-level independence cannot be verified from the feature arrays, because IDs are not retained; any corrected evaluation should enforce patient-level separation before building features.
- Data augmentation trains on more rows than REAL-only. Report training sample counts and compare size-matched baselines separately.
- AUROC can fail with a single-class training set because predict_proba may have one column. A corrected run should define single-class behavior explicitly.
- The original model, seed sequence, sampling and output schema are retained. The exact original results have not been independently reproduced.

Corrected analyses must be separately versioned, use authorized local inputs and reuse existing synthetic cohorts without calling an LLM. Never overwrite historical metrics.
