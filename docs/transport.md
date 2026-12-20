# Auditing a transferred scale

The function transport_audit takes observed differences, predicted differences, an externally fixed nonnegative factor and optional study identifiers. The same study-balanced loss as in [decision](decision.md) applies. Evaluate a fixed factor once. Never use this diagnostic to refit an external experiment.

For the empirical loss L(a) = sum w |a p − d|, define g as the sum of w p sign(p − d) over non-ties and h as the sum of w |p| over ties. The left and right slopes at 1 are g − h and g + h. Convexity gives

    L(a) − L(1) ≥ (a − 1) × (g + h)    if a ≥ 1
    L(a) − L(1) ≥ (a − 1) × (g − h)    if a ≤ 1

A strictly positive right slope means every expansion increases the measured loss on this sample. This compares a readout to itself. It says nothing directly about a change of method, upstream model or future cohort.

The set of nonnegative multipliers satisfying L(a) ≤ L(1) is a closed interval containing one. When predicted mass M = sum w |p| > 0, reverse triangle inequality gives L(a) ≥ a M − 1, so no admissible factor exceeds (1 + L(1))/M. The code bisects each side of 1 within those bounds using convexity. All-zero predictions give the entire nonnegative ray. The endpoints describe the observed loss curve. They are not uncertainty limits. Use common, well-scaled finite inputs for numerical work.

The reported loss_change compares the given multiplier against 1. Negative values indicate reduced error. The lower_bound is the directional convex bound and may be negative. See the unit tests for kinks, sign reversals and flat minima.
