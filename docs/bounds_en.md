# Correction bounds for shared specimens

[Project overview](../README.md) · [中文版](bounds_zh.md)

When one specimen appears in several comparisons, correcting each difference independently can assign incompatible scores to that specimen. The **pairwise bound** gives the highest fidelity score attainable if each pair can be adjusted independently. The **joint bound** gives the highest score attainable when each specimen must have one score across all comparisons.

Both bounds use the measured differences. They establish what is feasible for a given set of specimens and correction intervals. Learning a correction rule and evaluating it on new specimens are separate tasks.

## A five-specimen example

After installation, run the built-in demonstration for the full results. The second command prints a shorter summary from the repository root.

```sh
python -m scpathaudit.bounds
python examples/bounds.py
```

Each of A, B and C is compared with both X and Y. For A and B, the measured difference is 2 and the initial prediction is 1. For C, the corresponding values are 4 and 3. The two layouts differ in which pairs receive the smaller allowable increments.

| Specimen | Row layout vs X | Row layout vs Y | Diagonal layout vs X | Diagonal layout vs Y |
|---|---:|---:|---:|---:|
| A | 1 | 1 | 1 | 0.5 |
| B | 0.5 | 0.5 | 0.5 | 1 |
| C | 1 | 1 | 1 | 1 |

Each entry is the maximum increase in the predicted difference. The resulting bounds are shown below.

| Output | `row` | `diagonal` |
|---|---:|---:|
| Initial fidelity, `initial_skill` | 0.6250 | 0.6250 |
| Pairwise bound, `pair_skill` | 0.9375 | 0.9375 |
| Joint bound, `joint_skill` | 0.9375 | 0.8750 |
| Cost of consistency, `consistency_cost` | 0 | 0.0625 |
| Minimum joint relative L2 error, `joint_l2` | 0.1021 | 0.1443 |

**Why does the diagonal layout lower the joint bound?** At the pairwise optimum, A exceeds X by 2 and Y by 1.5. This puts Y 0.5 above X. Yet B exceeds X by 1.5 and Y by 2, which puts Y 0.5 below X. No single set of specimen scores satisfies both requirements.

For a target of 0.90, the pairwise bound alone would leave both layouts under consideration. The joint bound rules out the diagonal layout. The row layout permits a score of 0.90, although a specific correction rule may achieve less.

## Prepare a contrast table

Use one dataset, expression measure and prediction method per file. Save a UTF-8 tab-separated file with exactly the five columns below. The [example table](../examples/contrasts.tsv) contains the diagonal layout.

```tsv
left	right	d	raw	step
A	X	2	1	1
A	Y	2	1	0.5
B	X	2	1	0.5
B	Y	2	1	1
C	X	4	3	1
C	Y	4	3	1
```

Run the following command from the repository root to print a JSON report.

```sh
python -m scpathaudit.bounds --input examples/contrasts.tsv
```

- **Specimen identifiers.** Use `left` and `right` to identify two distinct specimens. Reuse each identifier consistently across rows. Give separate biopsies from one patient distinct identifiers. Use group prefixes if identifiers would otherwise collide.
- **Contrasts.** Enter the observed difference in `d` and the initial predicted difference in `raw`. Subtract the right score from the left in both columns. Each column must be consistent with its own set of specimen scores. Keep sufficient precision to preserve this consistency.
- **Permitted change.** The signed increment `step` sets the other endpoint of the interval. For `raw` = 3 and `step` = `-0.8`, any value from 2.2 to 3 is allowed. Set `step` to 0 to hold a difference fixed.
- **Validation.** Include each unordered pair once. The program rejects reversed duplicates, self-comparisons, missing or nonfinite values, and tables in which every measured difference is zero.

Keep identifiable data outside the repository. Use synthetic identifiers in shared examples.

## Python interface

```python
from scpathaudit.bounds import read_contrasts, recovery_bounds

data = read_contrasts("examples/contrasts.tsv")
result = recovery_bounds(**data)
print(result["joint_skill"])  # 0.875
```

`recovery_bounds(left, right, d, raw, step)` also accepts five one-dimensional lists of equal length. Each pair has equal weight. The solver constructs dense matrices, so it is designed for specimen-level comparisons. Millions of cell pairs would require substantial memory.

## Derivation

For pair $e$, let $d_e$ denote the measured difference, $p_e$ the initial prediction and $u_e$ the signed increment. Let $I_e$ be the closed interval with endpoints $p_e$ and $p_e+u_e$. Write $D=\sum_e |d_e|>0$.

Clipping $d_e$ to $I_e$ gives its closest feasible value $q_e$. Allowing each pair to take this value yields the pairwise bound in equation (4).

$$
S_{\mathrm{pair}} = 1-\frac{\sum_e |d_e-q_e|}{D}
$$

Let $B$ have one row per pair and one column per specimen. Each row contains $+1$ for the left specimen, $-1$ for the right and zeros elsewhere. For a vector of specimen scores $s$, the vector $Bs$ contains all implied differences.

For every $x_e\in I_e$, the point $q_e$ lies between $d_e$ and $x_e$. Consequently, $|d_e-x_e|=|d_e-q_e|+|q_e-x_e|$. Summing over pairs and minimizing the second term subject to $Bs\in I=\prod_e I_e$ gives the joint bound in equation (5).

$$
S_{\mathrm{joint}} = S_{\mathrm{pair}} -
\frac{\displaystyle\min_{s:\,Bs\in I}\sum_e |(Bs)_e-q_e|}{D}
$$

The solver computes the subtracted term, `consistency_cost`, by linear programming. The initial predictions are feasible, so $S_{\mathrm{initial}}\leq S_{\mathrm{joint}}\leq S_{\mathrm{pair}}$. The bounds coincide exactly when a single vector of specimen scores realizes all pairwise optima.

## Reading the remaining outputs

- `joint_skill` corresponds to $S_{\mathrm{donor}}$ in the study. The separate `donor_capacity` function averages endpoint coefficients and therefore describes a different set of permitted updates.
- `initial_l2`, `pair_l2` and `joint_l2` give the relative Euclidean error $\lVert d-x\rVert_2/\lVert d\rVert_2$ for the initial, pairwise and joint solutions. Lower values indicate smaller errors. The program solves a separate quadratic optimization problem for `joint_l2` because the optimal L1 and L2 corrections can differ.
- `specimens` and `pairs` count distinct specimens and comparisons. `cycle_rank` counts independent cycles in the comparison graph. A graph without cycles always gives equal bounds. A graph with cycles can also give equal bounds if all optimal contrasts are consistent.
- `l1_duality_gap` reports the normalized linear programming duality gap. `squared_l2_gap` bounds the remaining optimization error for squared relative L2 loss by linearization. Both quantify numerical accuracy. Neither measures sampling uncertainty.
