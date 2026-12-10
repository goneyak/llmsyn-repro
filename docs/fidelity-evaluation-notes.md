# Fidelity evaluation

The current evaluation uses Total Variation Distance (TVD) for nominal features, the Kolmogorov–Smirnov (KS) statistic for numeric/count features, and the historical pairwise Maximum Mean Discrepancy (MMD²) protocol. New results default to `outputs/eval/reruns/legacy/`. Original evaluation files are retained separately.

- TVD compares marginal nominal-category frequencies; it does not establish joint fidelity.
- KS compares ordered age and count distributions. Counts are discrete, ties may affect standard KS p-value calibration, and multiple comparisons require caution. Missing or unavailable features may be skipped in the legacy code.
- Legacy MMD uses a Gaussian kernel over arbitrary ordinal encodings of nominal ICD categories; distances depend on category enumeration and may not be comparable between cohorts. The kernel includes diagonal terms, making this a biased V-statistic, not an unbiased U-statistic.
- MMD uses only the first procedure and first comorbidity, losing multi-code information. The legacy parser treats a string "[]" differently from an empty list; this behavior is preserved explicitly in regression tests.
- Fixed sampling seeds support repeatability but do not establish uncertainty. Unequal sample sizes and bandwidth choice affect the statistic.

A separately versioned corrected analysis could use categorical equality kernels or shared one-hot encodings, a justified bandwidth, explicit missingness semantics, and resampling uncertainty. These changes belong to a separately versioned analysis; the corresponding historical metrics have not been recalculated.
