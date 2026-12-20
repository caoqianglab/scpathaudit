"""Additive error accounting for signed, paired predictions."""

import numpy as np

from .metrics import _matrix


def contrast_budget(observed, predicted):
    """Return absolute and normalized penalties for each panel.

    Pass matching unit vectors or unit-by-panel matrices. For opposite signs,
    the reversal penalty is twice the smaller of the two magnitudes. Every
    donor's absolute error is counted once. A zero total observed magnitude
    leaves normalized contributions and skill undefined.
    """
    x, y = map(_matrix, (observed, predicted))
    if x.shape != y.shape:
        raise ValueError("shapes must match")
    a, b = np.abs(x), np.abs(y)
    den = a.sum(0)
    terms = {
        "attenuation": np.maximum(a - b, 0),
        "overshoot": np.maximum(b - a, 0),
        "reversal": 2 * np.minimum(a, b) * (np.sign(x) != np.sign(y)),
    }

    def ratio(v):
        return np.divide(v, den, out=np.full_like(den, np.nan), where=den > 0)

    res = {"observed_mass": den, "skill": 1 - ratio(np.abs(x - y).sum(0))}
    for name, v in terms.items():
        res[name + "_sum"] = v.sum(0)
        res[name] = ratio(v.sum(0))
    return res
