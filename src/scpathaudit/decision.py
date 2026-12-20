"""Study-balanced calibration and constrained method selection for paired contrasts."""

from dataclasses import dataclass
import numpy as np

from .data import _strings


def _arrays(observed, predicted, study):
    d, p = (np.asarray(v, dtype=float) for v in (observed, predicted))
    if d.ndim != 1 or not len(d) or p.shape != d.shape or not np.isfinite([p, d]).all():
        raise ValueError("provide two aligned finite nonempty vectors")
    labels = _strings(study, "study") if study is not None else np.repeat("all", len(d))
    if len(labels) != len(d):
        raise ValueError("misaligned study labels")
    names, ind = np.unique(labels, return_inverse=True)
    mass = np.bincount(ind, weights=abs(d))
    if (mass <= 0).any() or not np.isfinite(mass).all():
        raise ValueError("each study requires positive finite observed contrast mass")
    return d, p, 1.0 / mass[ind] / len(names)


def _fit(d, p, w, bounds):
    lo, hi = map(float, bounds)
    if not (0 <= lo <= 1 <= hi):
        raise ValueError("require a nonnegative interval containing one")
    nz = p != 0
    if not nz.any():
        return 1.0
    ratio = d[nz] / p[nz]
    idx = np.argsort(ratio, kind="stable")
    u = (abs(p[nz]) * w[nz])[idx]
    if not np.isfinite(u).all() or not np.isfinite(ratio).all():
        raise ValueError("rescale inputs to avoid numerical overflow")
    c = np.cumsum(u)
    if not 0 < c[-1] < np.inf:
        raise ValueError("rescale inputs to stabilize weights")
    j = np.searchsorted(c, c[-1] * 0.5)
    return float(np.clip(ratio[idx[j]], lo, hi))


def fit_scale(observed, predicted, study=None, bounds=(0.5, 2.0)):
    """Fit on development donors only. Each study receives equal weight."""
    return _fit(*_arrays(observed, predicted, study), bounds)


def scale_audit(observed, predicted, study=None):
    """Oracle diagnostic on evaluation data. Never use as a fitted test result.

    The residual includes noise and every error that a common nonnegative
    multiplier cannot repair. No unique causal interpretation is implied.
    """
    d, p, w = _arrays(observed, predicted, study)
    a = _fit(d, p, w, (0, np.inf))
    loss = float(w @ abs(d - p))
    residual = float(w @ abs(d - a * p))
    bound = float(w @ (abs(d) * (np.sign(d) != np.sign(p))))
    return dict(
        skill=1 - loss,
        oracle_scale=a,
        ceiling=1 - residual,
        reducible=loss - residual,
        residual=residual,
        sign_floor=bound,
    )


@dataclass(frozen=True)
class Decision:
    """Frozen policy, method summaries in input order and transfer scores by held study."""

    method: str
    factor: float
    abstained: bool
    studies: tuple
    factors: tuple
    transfer: tuple
    eligible: tuple


def select_method(
    observed,
    predictions,
    study,
    donor,
    methods,
    mixing,
    baseline,
    *,
    reference="PCA",
    bounds=(0.5, 2.0),
    require_mixing=True,
):
    """Choose by worst held-study skill after training-only scalar calibration.

    Supply one signed contrast per development donor. Columns match methods.
    Mixing rows must follow sorted unique study labels. Baseline breaks ties.
    The caller must separately enforce upstream training and query isolation.
    If no workflow qualifies, use the unscaled reference and flag abstention.
    """
    names = tuple(_strings(methods, "methods"))
    ids = _strings(donor, "donor")
    labels = _strings(study, "study")
    if len(set(names)) != len(names) or reference not in names or len(names) < 2:
        raise ValueError("require distinct methods including the reference")
    if len(set(ids)) != len(labels) or len(ids) != len(labels):
        raise ValueError("require one row per globally unique donor")
    levels = tuple(np.unique(labels))
    if len(levels) < 2:
        raise ValueError("need two or more development studies")
    d, p, mix, b = (np.asarray(v, float) for v in (observed, predictions, mixing, baseline))
    if (
        p.shape != (len(ids), len(names))
        or mix.shape != (len(levels), len(names))
        or b.shape != (len(names),)
        or not np.isfinite(mix).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("invalid prediction, mixing or baseline array")
    ref = names.index(reference)
    factors, cross, eligible = [], [], []
    for j, pred in enumerate(p.T):
        factors.append(fit_scale(d, pred, labels, bounds))
        scores = []
        for held in levels:
            tr = labels != held
            a = fit_scale(d[tr], pred[tr], labels[tr], bounds)
            scores.append(float(1 - abs(d[~tr] - a * pred[~tr]).sum() / abs(d[~tr]).sum()))
        cross.append(tuple(scores))
        eligible.append(
            bool(min(scores) > 0 and (not require_mixing or np.all(mix[:, j] > mix[:, ref])))
        )
    choices = [j for j, ok in enumerate(eligible) if ok]
    pick = max(choices, key=lambda j: (min(cross[j]), b[j], -j), default=ref)
    return Decision(
        names[pick],
        factors[pick] if choices else 1.0,
        not choices,
        levels,
        tuple(factors),
        tuple(cross),
        tuple(eligible),
    )
