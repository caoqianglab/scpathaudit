"""Diagnostics for a fixed, externally chosen readout multiplier."""

import numpy as np

from .decision import _arrays


def transport_audit(observed, predicted, factor, study=None):
    """Post-hoc loss slopes, guaranteed penalty and empirical non-worsening interval.

    Requires outcomes. Do not use these values to select a model or revise a
    multiplier on a test set. The interval denotes a level set of empirical
    loss, not a confidence interval. The unscaled comparator is the SAME
    method. The directional lower bound is not a bound for unseen donors.
    """
    d, p, w = _arrays(observed, predicted, study)
    a = float(factor)
    if not np.isfinite(a) or a < 0:
        raise ValueError("require a finite nonnegative multiplier")
    mass = float(w @ abs(p))
    z = p - d
    g = float(w @ (p * np.sign(z)))
    jump = float(w @ np.where(z == 0, abs(p), 0))
    left, right = g - jump, g + jump

    # Difference of absolute values evaluated without subtracting summed losses.
    def diff(v):
        return float(w @ (abs(v * p - d) - abs(z)))

    def edge(endpoint, slope):
        if slope > 0:
            return 1.0
        if diff(endpoint) <= 0:
            return endpoint
        inside, outside = 1.0, endpoint
        for _ in range(80):
            mid = inside + (outside - inside) / 2
            if mid == inside or mid == outside:
                break
            if diff(mid) <= 0:
                inside = mid
            else:
                outside = mid
        return inside

    if mass == 0:
        lo, hi = 0.0, np.inf
    else:
        cap = (1 + float(w @ abs(z))) / mass
        if not np.isfinite(cap):
            raise ValueError("rescale to stabilize the interval")
        lo, hi = edge(0.0, -left), edge(max(1.0, cap), right)
    return {
        "lower": lo,
        "upper": hi,
        "left_slope": left,
        "right_slope": right,
        "loss_change": diff(a),
        "lower_bound": (a - 1) * (right if a >= 1 else left),
    }
