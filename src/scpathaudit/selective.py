"""Selective correction on a fixed interval. Only reference training and audit use d."""

from dataclasses import dataclass

import numpy as np

from .context import _vec


def _inputs(base, proposals):
    p, e = _vec(base), _vec(proposals)
    if e.shape != p.shape + (3,):
        raise ValueError("Expected three additive residuals per contrast")
    m = np.median(e, axis=-1)
    same = np.all(e > 0, axis=-1) | np.all(e < 0, axis=-1)
    opposite = ((m > 0) & (p < 0)) | ((m < 0) & (p > 0))
    code = 4 * same.astype(int) + 2 * opposite.astype(int) + (np.abs(m) > np.abs(p))
    return p, m, code


def movement_audit(observed, base, step, dose):
    """Retrospective only. Return absolute losses and the pointwise reduction budget."""
    d, p, m, t = map(_vec, (observed, base, step, dose))
    if not (d.shape == p.shape == m.shape == t.shape) or np.any((t < 0) | (t > 1)):
        raise ValueError("Aligned contrasts and dose in [0,1] required")
    with np.errstate(over="raise", invalid="raise"):
        length = abs(m)
        # Avoid extrapolating the ratio far beyond either endpoint.
        amount = np.clip(np.sign(m) * (d - p), 0, length)
        r = np.divide(amount, length, out=np.zeros_like(amount), where=length > 0)
        gain = 2 * np.minimum(amount, length * t) - length * t
        return {
            "available": amount,
            "fraction": r,
            "used": gain,
            "missed": abs(amount - t * length),
            "irreducible": abs(d - p) - amount,
        }


@dataclass(frozen=True)
class SelectiveCorrection:
    """Quarter steps approved in each of eight contexts. No outcomes at inference."""

    steps: tuple

    def __post_init__(self):
        a = np.asarray(self.steps)
        if a.shape != (8,) or a.dtype.kind not in "iu" or np.any((a < 0) | (a > 4)):
            raise ValueError("Eight integer step counts from 0 to 4 required")
        object.__setattr__(self, "steps", tuple(map(int, a)))

    def decide(self, base, proposals):
        p, m, k = _inputs(base, proposals)
        t = np.where(m != 0, np.asarray(self.steps)[k] * 0.25, 0.0)
        with np.errstate(over="raise", invalid="raise"):
            return {
                "prediction": np.where(t == 0, p, p + t * m),
                "dose": t,
                "context": k,
                "step": m,
            }

    def predict(self, base, proposals):
        return self.decide(base, proposals)["prediction"]


def fit_selective(blocks, *, pooled=False, delete_one=True, common=False):
    """Fit on (regime, study, observed, base, proposals) reference blocks.

    Expects two omission regimes crossing the exact same studies. Returns
    a frozen rule and audit rows. Pooled drops context, common estimates
    a single unconditional grid optimum, ignoring robustness safeguards.
    """
    bank = {}
    width = None
    for regime, study, d, p, e in blocks:
        key = (regime, study)
        if key in bank:
            raise ValueError("Repeated study within a regime")
        p, m, c = _inputs(p, e)
        d = _vec(d)
        if p.ndim != 2 or p.shape != d.shape or width not in (None, p.shape[1]):
            raise ValueError("Expected aligned pairs by panels")
        width = p.shape[1]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            den = abs(d).sum(0)
            active = den > 1e-12
            if not active.any():
                raise ValueError("No measurable panels")
            amt = np.clip(np.sign(m) * (d - p), 0, abs(m))
            frac = np.divide(amt, abs(m), out=np.zeros_like(m), where=m != 0)
            w = np.divide(abs(m), den, out=np.zeros_like(m), where=active) / sum(active)
            code = c.ravel() if not (pooled or common) else np.zeros(p.size, dtype=int)
            # The step-wise absolute-loss gain divided by step length is in [-1,1].
            returns = 2 * np.clip(frac[..., None] * 4 - np.arange(4), 0, 1) - 1
            vals = [w] + [w * returns[..., j] for j in range(4)]
            bank[key] = np.stack(
                [np.bincount(code, v.ravel(), minlength=8) for v in vals], axis=1
            )
    states = list(dict.fromkeys(key[0] for key in bank))
    ids = list(dict.fromkeys(key[1] for key in bank))
    if len(states) != 2 or len(bank) != 2 * len(ids):
        raise ValueError("Two complete omission regimes required")
    b = np.stack([[bank[r, s] for s in ids] for r in states])
    if not np.isfinite(b).all():
        raise ValueError("Nonfinite training weights")
    decisions = []
    audit = []
    for k in range(1 if pooled or common else 8):
        v = b[:, :, k, :]
        n = (v[:, :, 0] > 0).sum(1)
        total = v.sum(1, keepdims=True)
        # Sum directly for a deleted study to avoid cancellation for highly unbalanced weights.
        if common:
            scores = np.sum(total, axis=0, keepdims=True)
        elif n.min() < 3:
            scores = None
        elif delete_one:
            scores = np.stack(
                [v[:, np.arange(len(ids)) != j].sum(1) for j in range(len(ids))], axis=1
            )
        else:
            scores = total
        if scores is None or np.any(scores[..., 0] <= 0):
            lower = None
            steps = 0
        else:
            lower = (scores[..., 1:] / scores[..., 0:1]).min((0, 1))
            steps = int(np.cumprod(lower > 0).sum())
        decisions.append(steps)
        audit.append(
            {
                "context": k,
                "support": tuple(map(int, n)),
                "worst": None if lower is None else tuple(map(float, lower)),
                "steps": steps,
            }
        )
    return SelectiveCorrection(tuple(decisions if len(decisions) > 1 else decisions * 8)), audit
