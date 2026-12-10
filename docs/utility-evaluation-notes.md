# Utility evaluation

The utility workflow uses Random Forest classifiers for mortality and respiratory diagnosis prediction, comparing real-only training, fully synthetic training and real-plus-synthetic augmentation over ten seeds. New runs write to `outputs/eval/reruns/legacy/` by default. Original results are retained separately.

## Methodological considerations

- Each cohort independently fits pandas categorical codes. Identical numerical feature values can represent different categories in different cohorts. A shared train-fitted encoder with explicit unknown handling is needed for a corrected experiment.
- The fallback in the legacy split samples from the entire real cohort if the remaining class-stratified sample is too small. It can overlap with training or repeat test rows. Warnings now expose this behavior, without changing the historical split.
- Patient-level independence cannot be verified from the feature arrays, because IDs are not retained; any corrected evaluation should enforce patient-level separation before building features.
- Data augmentation trains on more rows than REAL-only. Report training sample counts and compare size-matched baselines separately.
- AUROC can fail with a single-class training set because predict_proba may have one column. A corrected run should define single-class behavior explicitly.
- The current runner retains the legacy model, seed sequence and sampling protocol; its mortality output has seven groups per seed rather than the eight in the archived results. Exact numerical reproduction has not been independently verified.

For a corrected evaluation, reuse authorized local cohorts, version the analysis separately and preserve the original metrics. New LLM generation is unnecessary.
