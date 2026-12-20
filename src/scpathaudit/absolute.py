"""Experimental calibration with the same absolute loss as evaluation."""

from dataclasses import dataclass
import numpy as np

from .adapt import adjust_contrast
from .shift import proposal_features


@dataclass(frozen=True)
class AbsoluteCalibration:
    """Interpolate the bounded consensus and unrestricted median residual."""

    supported: float
    missing: float
    pooled: float

    def __post_init__(self):
        if not all(
            np.isscalar(x) and 0 <= x <= 1 for x in (self.supported, self.missing, self.pooled)
        ):
            raise ValueError("Expected three weights in [0,1]")

    def predict(self, base, proposals, shift, *, pooled=False, bounded=False):
        """The unrestricted version can change the direction of a contrast."""
        x = proposal_features(base, proposals)
        p = x[..., 0]
        gate = np.broadcast_to(np.asarray(shift, float), p.shape)
        if not np.isfinite(gate).all() or np.any((gate < 0) | (gate > 1)):
            raise ValueError("Shift must be in [0,1]")
        mix = self.pooled if pooled else self.supported * (1 - gate) + self.missing * gate
        a = adjust_contrast(p, proposals).step
        with np.errstate(over="raise", invalid="raise"):
            delta = (1 - mix) * a + mix * x[..., 1]
            if bounded:
                cap = np.minimum(np.abs(p) * 0.5, np.nextafter(np.abs(p), 0))
                delta = np.clip(delta, -cap, cap)
            return p + delta


def fit_absolute(blocks):
    """Exact weighted-median fit on training simulations.

    Each item contains regime (0 or 1), study ID, measured contrasts,
    base predictions (pairs by axes), and residual proposals (last axis 3).
    The optional bounded prediction is a sensitivity analysis and is not
    constrained to minimize this objective.
    """
    terms = [{}, {}]
    for regime, key, d, p, e in blocks:
        if (
            regime not in (0, 1)
            or not isinstance(key, str)
            or not key.strip()
            or key in terms[regime]
        ):
            raise ValueError("Invalid or repeated simulation")
        d = np.asarray(d, float)
        a = adjust_contrast(p, e).corrected
        if d.shape != a.shape or d.ndim != 2 or not np.isfinite(d).all():
            raise ValueError("Invalid measured contrasts")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            den = np.abs(d).sum(0)
            valid = den > 1.0e-12
            if not valid.any():
                raise ValueError("No measurable panel")
            step = np.asarray(p, float) + np.median(e, axis=-1) - a
            i, j = np.where((step != 0) & valid)
            breaks = (d[i, j] - a[i, j]) / step[i, j]
            wt = np.abs(step[i, j]) / den[j] / valid.sum()
            terms[regime][key] = np.stack([breaks, wt])
    if not terms[0] or set(terms[0]) != set(terms[1]):
        raise ValueError("Require matched simulations from both regimes")

    def solve(parts):
        cut, w = np.hstack(parts)
        if not w.size or w.sum() == 0:
            return 0.0
        o = np.argsort(cut, kind="stable")
        k = np.searchsorted(w[o].cumsum(), w.sum() / 2)
        return float(np.clip(cut[o[k]], 0, 1))

    u, v = [list(h.values()) for h in terms]
    return AbsoluteCalibration(solve(u), solve(v), solve(u + v))
