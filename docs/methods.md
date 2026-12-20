# Estimands and interpretation

## Holdouts

Keep the ordered assayed universe fixed. Reserve the union of all target genes. Let D be the sum of all remaining raw counts in a cell. Fail on D = 0. Use log(1 + 10000 c / D) both for non-target input and, separately, for target measurements. Compute an equally weighted positive-arm mean minus the negative-arm mean. An absent arm contributes zero. Each supplied arm requires at least two assayed genes by default. Coverage means represented in the platform manifest. Biological zero and absent feature have distinct meanings. Shared normalization can induce association. Report adjusted ranks and sensitivity analyses.

In each held-out group every donor appearing in the test rows is purged from training. Model fitting sees only the training rows. The default algorithm selects 2,000 variable genes by standardized log dispersion within up to 20 expression bins. Training genes require at least min(10, max(2, floor(n / 50))) detections and variance above 1e-9. Standardize with training means and population standard deviations, clip to ±10 and recenter using training rows. Use randomized SVD with 20 oversampling dimensions, four power iterations, seed 20,261,220 and 30 components. The sparse matrix is densified for selected genes. Limit memory by choosing appropriate training and feature counts. Near ties can vary across BLAS builds. Keep input order and environment fixed for exact replication.

The neighbor readout averages 30 reference targets in Euclidean space. Boundary ties use the lowest input indices. The centered multivariate ridge uses an unpenalized intercept and penalty 1 on slopes. The constant prediction is the reference mean. All three readouts use reference responses. The representation is fitted without target genes. These readouts estimate accessibility of the masked signal and should not be described as three integration algorithms.

## Factorial experiment

Studies must nest within tissues for this option. A test study is always absent from fitting and lookup. The tissue condition additionally excludes all other studies from the test tissue, with donor purging. Define the following scores for identical query libraries.

| Corner | Projection fit | Reference |
| --- | --- | --- |
| A | Exclude study | Exclude study |
| B | Exclude study | Exclude tissue |
| C | Exclude tissue | Exclude study |
| D | Exclude tissue | Exclude tissue |

The projection contribution is [(A − C) + (B − D)] / 2. The reference contribution is [(A − B) + (C − D)] / 2. Their sum is A − D. The calculation averages both removal orders, splitting interaction equally. Negative terms are allowed. The generic factorial_effects function returns final minus initial, so the withdrawal convention in decompose reverses its sign. Matched libraries and complete scores are required for a defined decomposition. Changes in available cells and domain composition accompany withdrawal. The two terms describe the intervention on a particular pipeline. They do not establish biological causation. A tissue represented by one study supplies no within-tissue comparison.

## Endpoints

Spearman correlation uses average ranks within each library. Partial rank correlation projects centered ranks of each variable off non-target UMI and detection ranks, then correlates residuals. Undefined or degenerate results are missing. Report the number of evaluable libraries and donors. Aggregate libraries within each donor, then give donors equal weight in a study. For a cross-study estimate specify study weights and the target population. Similar cell ordering can coexist with a distorted donor contrast.

For donor i, let d be the observed regional difference and p the predicted difference. Use paired_contrasts on aligned regional summaries, then contrast_metrics on one vector pair. Skill = 1 − sum |p − d| / sum |d|. Skill one denotes perfect prediction, zero matches the absolute error of constant zero contrast, negative values indicate larger error. Amplitude = sum |p| / sum |d|. Slope = sum(dp) / sum(d²). Direction credits a match as 1, a predicted tie as 0.5, and a reversal as 0, excluding exact observed ties. Report absolute errors and raw contrasts when denominators are small. Ratios are undefined at zero denominator. Estimates can be unstable for small samples.

With paired resampling, keep all libraries and scenarios of an individual together. Fixed-prediction resampling does not quantify uncertainty from model training or population shifts. Training sets overlap across folds. Reserve independent phenotyping for biological claims. Same-library cell splits address sampling variability and cannot supply independent patient validation.

## Separating loss of magnitude from reversal

Call contrast_budget(observed, predicted) on one matched donor vector or an array of donors by panels. For a pair with a = |d| and b = |p|, absolute error equals max(a − b, 0) + max(b − a, 0) + 2 min(a, b) I(dp < 0). The three terms respectively measure attenuation, overshoot and the additional penalty for a reversal. Sum over donors and divide by the sum of a. The three normalized penalties plus skill equal one. A zero denominator leaves fractions undefined. Absolute sums remain available. This is an algebraic partition of prediction error. It does not identify mechanisms, and rare high-magnitude units can dominate. Report per-donor values and omit-one sensitivity. This descriptive extension should be distinguished from prespecified tests.
