# Selective recovery of paired molecular differences

The inputs to a decision are a mapped contrast p and three additive proxy residual contrasts e. Fix m = median(e). A policy can move to p + a m at doses a in {0, .25, .5, .75, 1}. The original p is always available. This is an optional research estimator for a contrast between two libraries. A collection of its pairwise predictions need not correspond to additive library levels.

## Training

Call fit_selective(blocks) with one (regime, study, d, p, e) per study and omission regime, in identical units. Supply exactly two crossed regimes, e.g. excluding the study from neighbor/proxy readouts or excluding the whole tissue. d and p are pair-by-panel arrays, e adds a final axis of length 3. d is measured on reserved reference cells. Generate reference predictions without retrieving the omitted data as neighbors or using their targets to train proxies. A frozen representation may still include training studies. Independent external studies must be absent from the entire training pipeline. At least three contributing training studies per regime are needed to act. Do not mix repeated patient splits into the list of independent studies.

For m ≠ 0, r = clip((d-p)/m, 0, 1). The continuous oracle can remove |m|r of the original loss. It leaves distance from d to the segment [p,p+m] (endpoints in either order). At dose a the residual room is |m||r-a|, so gain is |m|(2 min(r,a) − a). For zero movement all gains are zero. The four gains per unit step length are 2 clip(4r-j,0,1) − 1, for j = 0,1,2,3. They are nonincreasing. Worst-case averages over the same deletions preserve this order. An unsupported first step therefore precludes a later step under the same marginal test.

Within each omission regime, study and measurable panel, weight by |m| divided by the sum of absolute d for that panel times the number of measurable panels. This estimates gain per unit movement in the normalized absolute-error objective. Use code 4 for sign unanimity (strict), 2 for opposition to p, 1 for |m| > |p|, adding these flags to form a code 0–7. Retain a quarter step if the smallest weighted mean return in the stratum across regimes and deleting each study is strictly positive. The minimum is a deterministic sensitivity calculation, not a confidence bound or a guarantee on a future cohort. Missing support defaults to zero movement.

## Application and controls

Use rule.decide(p,e) for the prediction, chosen dose, median step and context. No observed outcome is accepted. Swapping the comparison arms changes prediction sign and leaves the dose unchanged. Serialize the steps tuple as JSON and instantiate SelectiveCorrection(steps) on reload. The rule is map- and platform-specific.

Use common=True for a single unconditional optimal grid dose across regimes, pooled=True to remove stratification while retaining safeguards, or delete_one=False to remove the deletion test while retaining both regimes. Use movement_audit(d,p,m,dose) after freezing predictions. Oracle labels, decomposition and retrospective scores must not enter the application pathway. A negative gain is possible, even with a positive training margin.

