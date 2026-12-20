"""Scoring functions with explicit denominators and missing-data rules."""

from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy.stats import rankdata

from .data import _strings
from .engine import _indices


def _matrix(a):
    a = np.asarray(a, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite vector or matrix")
    return a


def rank_correlation(observed, predicted, adjust=None):
    """Columnwise Spearman or partial rank correlation; constants are NaN."""
    a, b = map(_matrix, (observed, predicted))
    if a.shape != b.shape:
        raise ValueError("shapes must match")
    if adjust is not None and len(_matrix(adjust)) != len(a):
        raise ValueError("adjustment length mismatch")
    if len(a) < 3:
        return np.full(a.shape[1], np.nan)
    a = rankdata(a, axis=0)
    b = rankdata(b, axis=0)
    a -= a.mean(0)
    b -= b.mean(0)
    if adjust is not None:
        x = rankdata(_matrix(adjust), axis=0)
        if len(x) != len(a):
            raise ValueError("adjustment length mismatch")
        x -= x.mean(0)
        if len(x) < np.linalg.matrix_rank(x) + 3:
            return np.full(a.shape[1], np.nan)
        inv = np.linalg.pinv(x)
        a -= x @ (inv @ a)
        b -= x @ (inv @ b)
    norm = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    valid = (np.linalg.norm(a, axis=0) > 1e-9) & (np.linalg.norm(b, axis=0) > 1e-9)
    return np.clip(
        np.divide((a * b).sum(0), norm, out=np.full(len(norm), np.nan), where=valid), -1, 1
    )


def contrast_metrics(observed, predicted):
    """Compare signed differences, one value per independent unit."""
    a, b = map(_matrix, (observed, predicted))
    if a.shape != b.shape or a.shape[1] != 1:
        raise ValueError("need matched vectors")
    a = a.ravel()
    b = b.ravel()
    den = np.abs(a).sum()
    err = abs(a - b)
    sign = np.sign(a) * np.sign(b)
    return {
        "n": len(a),
        "n_direction": int((a != 0).sum()),
        "mae": float(err.mean()),
        "skill": float(1 - err.sum() / den) if den else np.nan,
        "amplitude": float(abs(b).sum() / den) if den else np.nan,
        "slope": float(a @ b / (a @ a)) if den else np.nan,
        "direction": float(((1 + sign[a != 0]) / 2).mean()) if den else np.nan,
    }


def paired_contrasts(values, donor, region, positive, negative):
    """Average within donor and region before subtraction. Return complete pairs and excluded IDs."""
    y = _matrix(values)
    d = _strings(donor, "donor")
    r = _strings(region, "region")
    if (
        d.shape != (len(y),)
        or r.shape != d.shape
        or positive == negative
        or positive not in r
        or negative not in r
    ):
        raise ValueError("inconsistent metadata or identical regions")
    complete = []
    missing = []
    v = []
    for name in sorted(set(d[(r == positive) | (r == negative)])):
        i = (d == name) & (r == positive)
        j = (d == name) & (r == negative)
        if i.any() and j.any():
            complete.append(name)
            v.append(y[i].mean(0) - y[j].mean(0))
        else:
            missing.append(name)
    return complete, np.array(v).reshape(-1, y.shape[1]), missing


def factorial_effects(corners):
    """Exact average of marginal changes across all switch orders, up to 7 factors."""
    if not corners:
        raise ValueError("no corners")
    n = len(next(iter(corners)))
    if (
        not 1 <= n <= 7
        or len(corners) != 2**n
        or any(len(k) != n or not set(k) <= {0, 1} for k in corners)
    ):
        raise ValueError("expected a full binary factorial grid with 1 to 7 factors")
    values = {k: np.asarray(v, dtype=float) for k, v in corners.items()}
    template = values[(0,) * n]
    if any(v.shape != template.shape or not np.isfinite(v).all() for v in values.values()):
        raise ValueError("all corners must have the same shape and be finite")
    effects = np.zeros((n,) + template.shape)
    count = 0
    for order in permutations(range(n)):
        state = [0] * n
        prev = template
        for j in order:
            state[j] = 1
            cur = values[tuple(state)]
            effects[j] += cur - prev
            prev = cur
        count += 1
    return effects / count


def score_libraries(data, query, predicted, method):
    """Produce paired prediction/measurement diagnostics at library resolution."""
    p = _matrix(predicted)
    q = _indices(query, len(data.y))
    if p.shape != data.y[q].shape:
        raise ValueError("prediction shape mismatch")
    groups = data.obs["library"][q]
    out = []
    for lib in sorted(set(groups)):
        sub = np.flatnonzero(groups == lib)
        i = q[sub]
        k = i[0]
        x = data.y[i]
        y = p[sub]
        r = rank_correlation(x, y)
        adj = rank_correlation(x, y, data.technical[i])
        for j, panel in enumerate(data.panels):
            out.append(
                {
                    "study": data.obs["study"][k],
                    "tissue": data.obs["tissue"][k],
                    "donor": data.obs["donor"][k],
                    "library": lib,
                    "method": method,
                    "panel": panel,
                    "n": len(i),
                    "rho": r[j],
                    "partial": adj[j],
                    "observed": x[:, j].mean(),
                    "predicted": y[:, j].mean(),
                    "mae": np.abs(x[:, j] - y[:, j]).mean(),
                }
            )
    return out
