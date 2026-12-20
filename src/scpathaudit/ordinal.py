"""Ordinal agreement with independent measurements and training-graph diagnostics."""

import numpy as np

from .data import _strings


def concordance(grade, score):
    """Concordance over all pairs with unequal grades. Score ties receive half."""
    g = np.asarray(grade, dtype=float)
    x = np.asarray(score, dtype=float)
    if (
        g.ndim != 1
        or x.shape != g.shape
        or not len(g)
        or not (np.isfinite(x).all() and np.isfinite(g).all())
    ):
        raise ValueError("need finite, aligned vectors")
    count = 0
    agree = 0.0
    for j in range(len(g)):
        d = g[j] - g[:j]
        k = d != 0
        count += k.sum()
        agree += np.sum((1 + np.sign(d[k]) * np.sign(x[j] - x[:j][k])) / 2)
    return {"comparisons": int(count), "concordance": float(agree / count) if count else np.nan}


def ordinal_by_donor(donor, grade, score):
    """Collapse repeats at each grade, retaining undefined single-grade donors."""
    ids = _strings(donor, "donor")
    g = np.asarray(grade, dtype=float)
    y = np.asarray(score, dtype=float)
    if (
        g.shape != ids.shape
        or y.shape != g.shape
        or not np.isfinite(g).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("inconsistent or missing grades and scores")
    rows = []
    for name in sorted(set(ids)):
        mask = ids == name
        levels = np.unique(g[mask])
        v = np.array([y[mask & (g == level)].mean() for level in levels])
        centered = levels - levels.mean()
        slope = (centered @ v) / (centered @ centered) if len(levels) > 1 else np.nan
        rows.append(
            dict(
                donor=name,
                levels=len(levels),
                minimum=float(levels.min()),
                maximum=float(levels.max()),
                slope=float(slope),
                **concordance(levels, v),
            )
        )
    return rows


def graph_diagnostics(reference_batch, original, corrected):
    """Per-row uniform local inverse Simpson, normalized mixing and overlap.

    Both matrices contain indices in the same training reference. Remove self
    before calling for reference-to-reference comparisons. Each row has k unique
    entries. This is a transparent equal-weight diagnostic, not scIB iLISI.
    """
    b = _strings(reference_batch, "reference_batch")
    _, groups = np.unique(b, return_inverse=True)
    num = int(groups.max() + 1)
    a, c = np.asarray(original), np.asarray(corrected)
    if a.ndim != 2 or c.shape != a.shape or not a.size or num < 2:
        raise ValueError("need aligned neighbors across batches")
    for v in (a, c):
        if (
            v.dtype.kind not in "iu"
            or v.min() < 0
            or v.max() >= len(b)
            or (np.diff(np.sort(v, axis=1), axis=1) == 0).any()
        ):
            raise ValueError("invalid or repeated training neighbors")
    labels = groups[c]
    mass = sum(np.mean(labels == j, axis=1) ** 2 for j in range(num))
    overlap = np.array([len(set(x) & set(y)) / len(x) for x, y in zip(a, c, strict=True)])
    return dict(simpson=1 / mass, mixing=(1 / mass - 1) / (num - 1), overlap=overlap)
