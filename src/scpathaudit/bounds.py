"""Retrospective interval bounds for contrasts with shared specimens.

The two L1 optima implement equations (4) and (5). Relative L2 uses its own
quadratic programme. These are validation diagnostics, not learned predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import orth
from scipy.optimize import linprog, minimize

_COLUMNS = ("left", "right", "d", "raw", "step")
_LP_OPTIONS = {"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9}


def _ids(values):
    keys = np.asarray(values, dtype=object)
    if keys.ndim != 1:
        raise ValueError("Specimen identifiers must be a vector")
    for key in keys:
        if isinstance(key, (bool, np.bool_)) or not isinstance(key, (str, int, np.integer)):
            raise ValueError("Use text or integer specimen identifiers")
        if not str(key).strip() or str(key) != str(key).strip():
            raise ValueError("Missing identifier or surrounding whitespace")
    return [str(key) for key in keys]


def _vector(values):
    if np.iscomplexobj(values):
        raise ValueError("Contrasts and updates must be real")
    try:
        a = np.asarray(values, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Expected numeric contrasts and updates") from exc
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected nonempty finite vectors")
    return a


def _incidence(left, right):
    """B s = left score minus right score. Each unordered pair has weight one."""
    keys = {key: i for i, key in enumerate(sorted(set(left + right)))}
    seen = set()
    for a, b in zip(left, right):
        if a == b:
            raise ValueError("A contrast needs two different specimens")
        pair = frozenset((a, b))
        if pair in seen:
            raise ValueError("Duplicate specimen pair, including reversed order")
        seen.add(pair)
    B = np.zeros((len(left), len(keys)))
    i = np.arange(len(left))
    B[i, [keys[k] for k in left]] = 1
    B[i, [keys[k] for k in right]] = -1
    return B


def _lp(c, matrix, rhs):
    fit = linprog(
        c, A_ub=matrix, b_ub=rhs, bounds=(None, None), method="highs", options=_LP_OPTIONS
    )
    if not fit.success:
        raise ArithmeticError(f"Linear programme failed: {fit.message}")
    return fit


def _l1(B, lo, hi, q):
    # For x inside the box, |d - x| = |d - q| + |q - x|, component by component.
    # Minimise sum(t) with lo <= B@s <= hi and |B@s - q| <= t.
    C = sparse.csr_matrix(B[:, 1:])  # fix the arbitrary origin of one score
    m = len(q)
    I = sparse.eye(m, format="csr")
    M = sparse.bmat([[C, None], [-C, None], [C, -I], [-C, -I]], format="csr")
    rhs = np.r_[hi, -lo, q, -q]
    c = np.r_[np.zeros(C.shape[1]), np.ones(m)]
    result = _lp(c, M, rhs)
    lam = result.ineqlin.marginals
    gap = abs(result.fun - rhs @ lam)
    checks = (gap, np.max(M @ result.x - rhs), np.max(lam), np.max(abs(M.T @ lam - c)))
    if not np.isfinite(checks).all() or max(checks) > 1e-7:
        raise ArithmeticError("L1 optimality certificate failed")
    return float(result.fun), float(gap)


def _l2(Q, lo, hi, p, d):
    # Q has orthonormal columns spanning the space of specimen-score differences.
    # Solve in this space, then bound the squared-loss error by linearising at x.
    U, v = np.vstack((Q, -Q)), np.r_[hi, -lo]
    target = Q.T @ d
    res = minimize(
        lambda x: 0.5 * np.sum((x - target) ** 2),
        Q.T @ p,
        jac=lambda x: x - target,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda x: v - U @ x, "jac": lambda x: -U},
        options={"ftol": 1e-13, "maxiter": 600},
    )
    x = res.x
    if not np.isfinite(x).all() or np.max(U @ x - v) > 1e-8:
        raise ArithmeticError(f"Relative L2 feasibility check failed: {res.message}")
    grad = x - target
    cert = _lp(grad, U, v)
    gap = 2 * abs(grad @ x - cert.fun) / (d @ d)
    if not np.isfinite(gap) or gap > 1e-7:
        raise ArithmeticError(f"Relative L2 optimality certificate failed: {res.message}")
    return float(np.linalg.norm(d - Q @ x) / np.linalg.norm(d)), float(gap)


def recovery_bounds(left, right, d, raw, step):
    """Evaluate a single measured contrast network with fixed update intervals.

    Each row describes a left-minus-right contrast with measured value d,
    initial prediction raw, and signed increment step. Supply one row per
    distinct pair. Both d and raw must be differences of specimen scores.
    Increments may differ across edges. L1 skill is higher when recovery is
    better. Relative L2 is an error, so lower is better.
    """
    left, right = _ids(left), _ids(right)
    d, p, u = map(_vector, (d, raw, step))
    if not (len(left) == len(right) == len(d) == len(p) == len(u)):
        raise ValueError("All five columns must have the same length")
    scale = np.max(abs(d))
    if scale == 0:
        raise ValueError("Measured contrasts must have positive total magnitude")
    # Use one common scale so that solver tolerances do not depend on assay units.
    with np.errstate(over="raise", invalid="raise"):
        try:
            end = (p + u) / scale
            p, d = p / scale, d / scale
        except FloatingPointError as exc:
            raise ValueError("Update endpoint or relative scale is out of range") from exc
    B = _incidence(left, right)
    Q = orth(B)
    for name, vector in (("raw", p), ("d", d)):
        if np.max(abs(vector - Q @ (Q.T @ vector))) > 1e-8:
            raise ValueError(f"{name} is inconsistent with one score per specimen")
    lo, hi = np.minimum(p, end), np.maximum(p, end)
    q = np.clip(d, lo, hi)
    D = np.sum(abs(d))
    base = 1 - np.sum(abs(d - p)) / D
    pair = 1 - np.sum(abs(d - q)) / D
    raw_l2 = np.linalg.norm(d - p) / np.linalg.norm(d)
    pair_l2 = np.linalg.norm(d - q) / np.linalg.norm(d)
    cycles = len(d) - Q.shape[1]
    if cycles == 0:
        # On a forest every choice of edge differences has specimen scores.
        cost, gap1, bound_l2, gap2 = 0.0, 0.0, pair_l2, 0.0
    else:
        delta, gap1 = _l1(B, lo, hi, q)
        cost = delta / D
        bound_l2, gap2 = _l2(Q, lo, hi, p, d)
    joint = pair - cost
    if not (base - 1e-7 <= joint <= pair + 1e-7 and pair_l2 - 1e-7 <= bound_l2 <= raw_l2 + 1e-7):
        raise ArithmeticError("Inconsistent ordering of the fitted bounds")
    return {
        "specimens": B.shape[1],
        "pairs": len(d),
        "cycle_rank": cycles,
        "initial_skill": float(base),
        "pair_skill": float(pair),
        "joint_skill": float(joint),
        "consistency_cost": float(cost),
        "initial_l2": float(raw_l2),
        "pair_l2": float(pair_l2),
        "joint_l2": float(bound_l2),
        "l1_duality_gap": float(gap1 / D),
        "squared_l2_gap": float(gap2),
    }


def read_contrasts(path):
    """Parse a UTF-8 TSV containing exactly one network."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(_COLUMNS) or set(fields) != set(_COLUMNS):
            raise ValueError("Use the five TSV columns: " + ", ".join(_COLUMNS))
        cols = {k: [] for k in _COLUMNS}
        for row in reader:
            if None in row or any(v is None or not v.strip() for v in row.values()):
                raise ValueError(f"Missing field or extra value on TSV line {reader.line_num}")
            for k in cols:
                cols[k].append(row[k])
    return cols


def demonstration():
    """Two assignments of the same six synthetic contrast triples."""
    left = ["A", "A", "B", "B", "C", "C"]
    right = ["X", "Y"] * 3
    d = np.array([2, 2, 2, 2, 4, 4])
    return {
        "row": recovery_bounds(left, right, d, d - 1, [1, 1, 0.5, 0.5, 1, 1]),
        "diagonal": recovery_bounds(left, right, d, d - 1, [1, 0.5, 0.5, 1, 1, 1]),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="TSV with left, right, d, raw, step. Default: demo."
    )
    args = parser.parse_args(argv)
    try:
        if args.input is None:
            report = demonstration()
        else:
            report = recovery_bounds(**read_contrasts(args.input))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, ArithmeticError, OSError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
