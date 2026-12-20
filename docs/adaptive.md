# Bounded adjustment of a pairwise contrast

This experimental layer operates after integration or projection. It returns differences for pairs. It does not change a latent embedding and its outputs need not be additive around cycles of three donors. It cannot repair a reversed ordering.

## Inputs

1. Reserve the union of all validation panel genes before normalization, feature selection and projection. Derive the normalization denominator from the remaining genes. Use training studies only to learn a projection and select its embedding genes. Supply an exhaustive list of those genes.
2. Aggregate log-expression and measured panel values by training library. Call `fit_shadow` on the training means. Each row receives equal weight. Multiple libraries per donor need a prespecified aggregation policy. Do not include query outcomes in this step.
3. Map both reference cells and query cells through `ShadowBridge.transform`. Independently obtain the nonnegative row-normalized reference-neighbor weights W from a frozen embedding. Use W to transfer reference panel measurements and each proxy to the query. Within each query donor average predictions and the difference between measured and transported proxy. Form differences between donors i and j. Pass the predicted difference p and the three proxy residual differences e to `adjust_contrast`. See [executable example](../examples/adaptive.py).
4. Evaluate on nonoverlapping reserve cells, using a reference assay or external label suited to the claim. Pairs sharing a donor are dependent. Use resampling of donors or studies for inference.

## Computation

After excluding embedding genes, sort remaining gene names by SHA256 of UTF-8 bytes and assign them round-robin to three blocks. These blocks share a normalization denominator, correlated transcription and training labels. They are disjoint in gene membership and are not independent replications. Feature selection may have examined them. Center each block X and panel matrix Y within training study. For each block fit Xᵀ(XXᵀ + λI)⁻¹Y with λ equal to 0.1 times the mean diagonal of XXᵀ by default. A block lacking within-study variation raises an error. Only differences between proxy outputs are interpretable.

Let I=[min e, max e]. Project zero onto I. Clip the result to ±b|p| for 0 ≤ b < 1. The default b is 0.5. This is a conservative step shared by all proposals. If I straddles zero the rule abstains. For true d, the gain in absolute error obeys

    −|step| ≤ |d−p| − |d−p−step| ≤ |step| ≤ b|p|.

If d−p lies in I the gain equals |step|, because the step is in the direction of that residual and cannot pass it. This is a conditional statement. The observed range of proxies has no nominal coverage. Even three agreeing blocks can increase error. Report empirical coverage, active decisions, helpful and harmful changes, as well as comparisons to the unadjusted map, fixed gain and unconstrained proposals. Do not select a budget on the reported holdout.

## Scope

The optional Harmony, Scanorama and scVI adapters are described in [integrations](integrations.md). Any mapping with neighbor weights can use this layer. The research comparison also used separate external scripts for Harmony2 and SysVI. Those solvers and trained weights are outside this package. No patient classification or clinical use is supported.
