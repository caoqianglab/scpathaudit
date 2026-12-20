"""Diagnostic bounds for fixed branches of a continuous monotone gate."""

import numpy as np


def gate_envelope(observed, supported, missing, achieved=None, *, tolerance=1e-12):
    """Bound normalized absolute-error skill on one study and axis.

    Allow a distinct [0,1] gate for every pair, even for pairs sharing
    donors. Each prediction must move monotonically and continuously
    between its supplied endpoints, after applying any clipping.
    Outcomes enter this retrospective diagnostic. Never use the bounds
    as achieved results or tune on a held-out evaluation cohort.
    """
    if not np.isscalar(tolerance) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid tolerance")

    def vector(x):
        if np.iscomplexobj(x):
            raise ValueError("Expected real array")
        a = np.asarray(x, dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all():
            raise ValueError("Expected a nonempty finite vector")
        return a

    d, a, b = map(vector, (observed, supported, missing))
    if a.shape != d.shape or b.shape != d.shape:
        raise ValueError("Shape mismatch")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scale = np.abs(d).sum()
        if scale <= tolerance:
            raise ValueError("No measurable contrast")
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        best = np.abs(d - np.clip(d, lo, hi))
        worst = np.maximum(np.abs(d - lo), np.abs(d - hi))
        width = hi - lo
        out = dict(
            pairs=d.size,
            sensitive=int((width > tolerance).sum()),
            floor=float(1 - worst.sum() / scale),
            ceiling=float(1 - best.sum() / scale),
            width_bound=float(width.sum() / scale),
        )
        if achieved is not None:
            v = vector(achieved)
            if v.shape != d.shape or np.any(v < lo - tolerance) or np.any(v > hi + tolerance):
                raise ValueError("Achieved predictions must lie inside the endpoint interval")
            out["achieved"] = float(1 - np.abs(d - v).sum() / scale)
            out["room"] = out["ceiling"] - out["achieved"]
        return out
