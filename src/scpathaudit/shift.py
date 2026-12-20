"""A reference-only tissue-shift score and bounded two-regime calibration."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from .data import _strings


def _matrix(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Require a finite, nonempty 2D matrix.")
    return x


def log_distance(x, reference):
    """Log cosine distance to the nearest reference library, floored at 1e-9."""

    def unit(v):
        v = _matrix(v)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(n == 0) or not np.isfinite(n).all():
            raise ValueError("Invalid library norms")
        return v / n

    return np.log(np.maximum(1.0e-9, 1 - (unit(x) @ unit(reference).T).max(axis=1)))


@dataclass(frozen=True)
class ShiftGate:
    """Monotone score, calibrated on synthetic omissions, not a probability of disease."""

    center: float
    scale: float
    intercept: float
    slope: float

    def __post_init__(self):
        if (
            self.scale <= 0
            or self.slope < 0
            or not np.isfinite([self.center, self.scale, self.intercept, self.slope]).all()
        ):
            raise ValueError("Invalid shift parameters")

    def score(self, x, reference):
        z = (log_distance(x, reference) - self.center) / self.scale
        return expit(self.intercept + self.slope * z)


def fit_gate(profiles, study, tissue):
    """Simulate omission of one study versus omission of its entire tissue.

    Profiles are training-only non-target library means. Each study and each
    regime has equal total weight. Exclude singleton tissues from simulations.
    """
    x = _matrix(profiles)
    s = _strings(study, "study")
    t = _strings(tissue, "tissue")
    if len(x) != len(s) or len(x) != len(t) or len(set(t)) < 2:
        raise ValueError("Require aligned library keys and at least two tissues")
    rows = []
    for k in np.unique(s):
        q = s == k
        if len(set(t[q])) != 1:
            raise ValueError("Provide single-tissue study identifiers.")
        target = t[q][0]
        if len(set(s[t == target])) < 2:
            continue
        for state, mask in enumerate([~q, t != target]):
            d = log_distance(x[q], x[mask])
            rows.extend((v, state, 1 / len(d)) for v in d)
    if not rows:
        raise ValueError("Need a replicated tissue")
    d, y, w = np.asarray(rows).T
    w = w / w.sum()
    center = w @ d
    scale = max(float(np.sqrt(w @ (d - center) ** 2)), 1e-6)
    z = (d - center) / scale

    def objective(p):
        v = p[0] + p[1] * z
        err = w * (expit(v) - y)
        return w @ (np.logaddexp(0, v) - v * y) + 0.05 * p[1] ** 2, np.array(
            [err.sum(), err @ z + 0.1 * p[1]]
        )

    fit = minimize(
        objective, [0.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(None, None), (0, None)]
    )
    if not fit.success:
        raise RuntimeError("Shift calibration did not converge")
    return ShiftGate(center, scale, *fit.x)


def proposal_features(p, e):
    """Include original, median proxy residual and zero-projected consensus."""
    p = np.asarray(p, float)
    e = np.asarray(e, float)
    if (
        not p.size
        or e.shape != p.shape + (3,)
        or not np.isfinite(e).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Need three finite proposals per contrast")
    return np.stack([p, np.median(e, axis=-1), np.clip(0, e.min(-1), e.max(-1))], axis=-1)


@dataclass(frozen=True)
class ShiftCalibration:
    """Residual coefficients in supported, missing and pooled simulations."""

    supported: tuple
    missing: tuple
    pooled: tuple
    scalar: float

    def __post_init__(self):
        for x in (self.supported, self.missing, self.pooled):
            if np.shape(x) != (3,) or not np.isfinite(x).all():
                raise ValueError("Invalid coefficients")
        for name in ("supported", "missing", "pooled"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not np.isscalar(self.scalar) or not np.isfinite(self.scalar):
            raise ValueError("Invalid scale")

    def predict(self, base, proposals, shift, *, pooled=False, budget=0.5):
        """Shift must be scalar or broadcast to the contrast shape."""
        x = proposal_features(base, proposals)
        p = x[..., 0]
        g = np.broadcast_to(np.asarray(shift, float), p.shape)
        if (
            not np.isfinite(g).all()
            or np.any((g < 0) | (g > 1))
            or not np.isscalar(budget)
            or not 0 <= budget < 1
        ):
            raise ValueError("Invalid gate or budget")
        coef = (
            np.array(self.pooled)
            if pooled
            else ((1 - g[..., None]) * self.supported + g[..., None] * self.missing)
        )
        cap = np.minimum(np.abs(p) * budget, np.nextafter(np.abs(p), 0))
        with np.errstate(over="raise", invalid="raise"):
            return p + np.clip((coef * x).sum(-1), -cap, cap)


def fit_calibration(blocks, penalty=0.1):
    """Fit to training-only (regime, study, observed, base, proposals) blocks.

    Each block is one study with all library pairs by axes. Only include
    simulations excluding that study from the readout and proxy fitting.
    A study must provide both regimes. All panels and studies get equal weight.
    """
    if not np.isscalar(penalty) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Invalid penalty")
    terms = [{}, {}]
    for state, key, d, p, e in blocks:
        if (
            state not in (0, 1)
            or not isinstance(key, str)
            or not key.strip()
            or key in terms[state]
        ):
            raise ValueError("Invalid or duplicate simulation")
        d = _matrix(d)
        x = proposal_features(p, e)
        if d.shape != x.shape[:-1]:
            raise ValueError("Outcome shape mismatch")
        with np.errstate(over="raise", invalid="raise"):
            scale = np.sqrt(np.mean(d * d, 0))
        valid = scale > 1e-10
        if not valid.any():
            raise ValueError("No measurable contrast")
        a = (x[:, valid, :] / scale[None, valid, None]).reshape(-1, 3)
        y = (d[:, valid] / scale[valid]).ravel() - a[:, 0]
        terms[state][key] = np.column_stack([a.T @ a, a.T @ y]) / len(a)
    if not terms[0] or set(terms[0]) != set(terms[1]):
        raise ValueError("Require both simulations for the same studies")
    u, v = [np.mean(list(h.values()), axis=0) for h in terms]
    pool = (u + v) / 2

    def solve(h):
        return tuple(np.linalg.solve(h[:, :3] + penalty * np.eye(3), h[:, 3]))

    return ShiftCalibration(
        solve(u), solve(v), solve(pool), float(1 + pool[0, 3] / (pool[0, 0] + penalty))
    )
