"""Absolute-error capacity with donor sharing and optional monotonicity."""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def donor_capacity(observed, first, last, left, right, score, *, weight=None):
    """Diagnostic for affine interpolation between two endpoint predictions.

    left and right are zero-based indices in score. Pair coefficient equals
    the mean of coefficients at the two indices. The ordered case requires
    a nondecreasing function of score and identical weights on exact ties.
    The unconstrained case can differ even on ties. These hindsight bounds
    require outcomes and must not be used as estimates of predictive skill.
    """

    def vec(v):
        if np.iscomplexobj(v):
            raise ValueError("Expected real vector")
        x = np.asarray(v, dtype=float)
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Nonempty finite vector required")
        return x

    d, a, b, g = map(vec, (observed, first, last, score))
    w = np.ones_like(d) if weight is None else vec(weight)
    if a.shape != d.shape or b.shape != d.shape or w.shape != d.shape or np.any(w < 0):
        raise ValueError("Unaligned values or invalid weights")
    n = len(d)
    ii, jj = np.asarray(left), np.asarray(right)
    if any(
        x.shape != d.shape
        or not np.issubdtype(x.dtype, np.integer)
        or x.min() < 0
        or x.max() >= len(g)
        for x in (ii, jj)
    ):
        raise ValueError("Invalid endpoint index")
    with np.errstate(over="raise", invalid="raise"):
        scale = w @ abs(d)
        if scale <= 1.0e-12:
            raise ValueError("No measurable contrast")
        u = d - a
        t = b - a
    w = w / scale

    def skill(p):
        return float(1 - w @ abs(d - p))

    def solve(group, increasing):
        # group partitions donor indices. Every gate is constrained to [0, 1].
        k = int(group.max()) + 1
        x = sparse.coo_matrix(
            (
                np.repeat(0.5 * t, 2),
                (np.repeat(np.arange(n), 2), group[np.column_stack((ii, jj)).ravel()]),
            ),
            shape=(n, k),
        ).tocsr()
        eye = sparse.eye(n, format="csr")
        A = sparse.bmat([[x, -eye], [-x, -eye]], format="csr")
        rhs = np.r_[u, -u]
        if increasing and k > 1:
            trend = sparse.diags([np.ones(k - 1), -np.ones(k - 1)], [0, 1], shape=(k - 1, k))
            A = sparse.vstack([A, sparse.hstack([trend, sparse.csr_matrix((k - 1, n))])])
            rhs = np.r_[rhs, np.zeros(k - 1)]
        result = linprog(
            np.r_[np.zeros(k), w],
            A_ub=A,
            b_ub=rhs,
            bounds=[(0, 1)] * k + [(0, None)] * n,
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not result.success:
            raise ArithmeticError(result.message)
        coef = result.x[:k]
        val = skill(a + x @ coef)
        if abs(val - (1 - result.fun)) > 1.0e-6 or (
            increasing and np.any(np.diff(coef) < -1.0e-7)
        ):
            raise ArithmeticError("Solver check failed")
        return val

    constant_group = np.zeros(len(g), int)
    free = solve(np.arange(len(g)), False)
    order = solve(np.unique(g, return_inverse=True)[1].reshape(-1), True)
    common = solve(constant_group, False)
    pair = skill(np.clip(d, np.minimum(a, b), np.maximum(a, b)))
    if min(np.diff([max(skill(a), skill(b)), common, order, free, pair])) < -1e-6:
        raise ArithmeticError("Bounds not nested")
    return dict(common=common, ordered=order, shared=free, independent=pair)
