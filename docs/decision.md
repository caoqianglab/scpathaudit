# Scale diagnostics and study-level decisions

The unit is a donor's signed expression contrast. Use the same orientation and feature scale in development and evaluation. Include unique donor keys across studies. For a training-only pipeline, tune nothing using a final validation set. The decision API receives predictions, never expression matrices. The investigator must make the upstream split safe.

## Why evaluate amplitude?

Let d be a measured difference and p a predicted difference. For a fixed embedding, multiplying the readout by any positive number preserves rank and the embedding graph. If p = c d, normalized absolute-error skill is 1 − |1 − c|. This ranges from 1 down without bound even with perfect ordering. Graph and rank measures therefore cannot determine this error. Conversely skill alone cannot determine rank. For d = (1,2), predictions (0,1) and (2,1) have equal absolute loss and opposite ordering.

## Exact decomposition

For each study s let D_s be the sum of absolute observed differences. Set w_i = 1/(S D_s), where S is the number of studies. If any D_s is zero, report an undefined score. The function raises ValueError in that case. Define L(a) = sum w_i |d_i − a p_i|. Every zero prediction adds a constant. All other terms are w_i |p_i| times the distance from a to d_i/p_i. The one-sided slopes change sign where the cumulative weight reaches half the total, hence a weighted median minimizes L. Use the lower weighted median, clipped to an interval that contains 1. All-zero predictions default to a = 1. Ties in floating point can choose either boundary of a flat minimum.

For a nonnegative minimizer a*, scale_audit reports skill 1 − L(1), reducible error L(1) − L(a*), residual L(a*), and ceiling 1 − L(a*). The three terms skill, reducible and residual sum to 1. The residual is at least the observed mass on zero or reversed predictions because every nonnegative scaling leaves their error at least |d|. The residual includes sampling variability, target noise and heterogeneity. This decomposition is a property of predictions under one scalar intervention. It cannot identify the biological cause.

A ceiling uses test labels and must never enter training or a reported deployable score. A frozen development scale can increase or decrease test skill. For a test multiplier a, the gap to ceiling is L(a) − L(a*). It cannot exceed |a − a*| times the weighted predicted mass, by the reverse triangle inequality. There is no guarantee that calibration improves transport.

## Decision API

See [the runnable example](../examples/decision.py). Columns of predictions follow methods. Mixing is a study-by-method array, with study labels sorted lexicographically. Baseline is a method vector of pre-existing scores used for tie-breaking. Follow these steps.

1. For each method, hold out one development study at a time. Fit a clipped factor on all remaining studies and compute held-out skill. Keep the smallest score.
2. Require positive skill in each direction and training mixing strictly above a reference in each fold. With require_mixing=False, keep the positive-skill condition only.
3. Maximize the smallest score. Break ties by the baseline and then column order. If no method qualifies, flag abstention and return the unscaled reference.
4. Use the factor fitted on all development studies for the selected method. Freeze before evaluation. The factor operates on the contrast readout only. It cannot repair an embedding or change rank.

The default [0.5,2] is a modeling choice. Calibrating across response scales, tissues or assays needs a separate transport check. Development resampling measures stability conditional on the trained references. Test uncertainty requires independent sampling units. Cross-group pair grids must be resampled by participating donors. Do not report per-cell or per-comparison confidence intervals for donor effects.
