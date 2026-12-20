"""Context-adaptive contrasts trained with balanced absolute loss."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import jensenshannon
from .adapt import adjust_contrast


def _vec(x):
    if np.iscomplexobj(x):
        raise ValueError("real-valued features required")
    x = np.asarray(x, float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("nonempty finite input required")
    return x


def neighborhood_context(neighbors, study, cluster, states=12):
    """Cell-level modal study share and reference-state fractions."""
    nn = np.asarray(neighbors)
    st = np.asarray(study)
    cl = np.asarray(cluster)
    if (
        not isinstance(states, int)
        or states < 1
        or cl.ndim != 1
        or st.shape != cl.shape
        or nn.ndim != 2
        or not nn.size
    ):
        raise ValueError("Bad dimensions")
    if (
        not np.issubdtype(nn.dtype, np.integer)
        or not np.issubdtype(cl.dtype, np.integer)
        or nn.min() < 0
        or nn.max() >= len(st)
        or cl.min() < 0
        or cl.max() >= states
    ):
        raise ValueError("Invalid reference index")
    if (np.diff(np.sort(nn, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate reference neighbor")
    ix = np.unique(st, return_inverse=True)[1].reshape(-1)

    def fractions(v, k):
        r = v[nn] + k * np.arange(len(nn))[:, None]
        return np.bincount(r.ravel(), minlength=k * len(nn)).reshape(len(nn), k) / nn.shape[1]

    return np.column_stack((fractions(ix, int(ix.max()) + 1).max(1), fractions(cl, states)))


def pair_context(base, proposals, left, right):
    """Use two summaries per pair, each with leading concentration then composition."""
    p, e, u, v = map(_vec, (base, proposals, left, right))
    if (
        p.ndim != 2
        or e.shape != p.shape + (3,)
        or u.ndim != 2
        or u.shape != v.shape
        or len(u) != len(p)
        or u.shape[1] < 2
    ):
        raise ValueError("Expected pairs by axes with two aligned feature matrices")
    if any((x < 0).any() or (x > 1).any() or not np.allclose(x[:, 1:].sum(1), 1) for x in (u, v)):
        raise ValueError("Invalid proportions")
    c = (u[:, 0] + v[:, 0]) / 2
    # scipy can give tiny negative divergences for numerically identical rows.
    with np.errstate(invalid="ignore"):
        js = jensenshannon(u[:, 1:], v[:, 1:], axis=1, base=2)
    if np.any(~np.isfinite(js) & (np.max(abs(u - v)[:, 1:], axis=1) > 1e-7)):
        raise ValueError("Invalid divergence")
    js = np.minimum(1.0, np.nan_to_num(js))
    with np.errstate(over="raise", invalid="raise"):
        r = np.ptp(e, axis=-1)
        den = r + abs(p) + abs(np.median(e, axis=-1))
        disagree = np.divide(r, den, out=np.zeros_like(p), where=den > 0)
        return np.stack(np.broadcast_arrays(c[:, None], js[:, None], disagree), axis=-1)


def _wm(x, w):
    o = np.argsort(x, kind="stable")
    h = w[o].cumsum()
    return x[o[np.searchsorted(h, h[-1] / 2)]]


@dataclass(frozen=True)
class ContextCalibration:
    thresholds: tuple
    weights: tuple
    pooled: float
    active: tuple
    limit: float = 1.5

    def __post_init__(self):
        if tuple(sorted(set(self.active))) != tuple(self.active) or not set(self.active) <= set(
            range(3)
        ):
            raise ValueError("Bad active feature list")
        if (
            len(self.weights) != 2 ** len(self.active)
            or len(self.thresholds) != 3
            or not np.isfinite(self.limit)
            or self.limit <= 0
        ):
            raise ValueError("Invalid dimensions or limit")
        for vec, bound in ((self.thresholds, 1), ((*self.weights, self.pooled), self.limit)):
            z = _vec(vec)
            if z.ndim != 1 or (z < 0).any() or (z > bound).any():
                raise ValueError("Invalid weight or threshold")

    def coefficient(self, features):
        x = _vec(features)
        if not x.ndim or x.shape[-1] != 3 or (x < 0).any() or (x > 1).any():
            raise ValueError("Three context columns in [0,1] required")
        k = np.zeros(x.shape[:-1], dtype=int)
        for j in self.active:
            k = 2 * k + (x[..., j] > self.thresholds[j])
        return np.asarray(self.weights)[k]

    def predict(self, base, proposals, features, *, pooled=False):
        a = adjust_contrast(base, proposals).corrected
        b = np.asarray(base, float) + np.median(proposals, axis=-1)
        w = self.coefficient(features)
        if w.shape != a.shape:
            raise ValueError("Context not aligned")
        with np.errstate(over="raise", invalid="raise"):
            return a + (self.pooled if pooled else w) * (b - a)


def fit_context(blocks, *, active=(0, 1, 2), limit=1.5, quadratic=False):
    """Fit from reference-only blocks of (d, base, proposals, features).

    Provide one block per training study and regime. Each study must
    contribute the same regimes. Features are not learned from outcomes.
    """
    parts = []
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid limit")
    use = tuple(active)
    if tuple(sorted(set(use))) != use or not set(use) <= set(range(3)):
        raise ValueError("Invalid feature list")
    for d, p, e, x in blocks:
        d, p, e, x = map(_vec, (d, p, e, x))
        if (
            p.ndim != 2
            or p.shape != d.shape
            or x.shape != p.shape + (3,)
            or (x < 0).any()
            or (x > 1).any()
        ):
            raise ValueError("Misaligned training block")
        a = adjust_contrast(p, e).corrected
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            step = p + np.median(e, axis=-1) - a
            den = abs(d).sum(0)
            valid = den > 1.0e-12
            if not valid.any():
                raise ValueError("No measurable panel")
            i, j = np.where((step != 0) & valid)
            bp = (d[i, j] - a[i, j]) / step[i, j]
            wt = abs(step[i, j]) / den[j] / valid.sum()
            parts.append((bp, wt, x[i, j], x.reshape(-1, 3), np.full(p.size, 1 / p.size)))
    if not parts:
        raise ValueError("No blocks")
    bp, w, sub, allx, allw = [np.concatenate(z) for z in zip(*parts, strict=True)]
    th = tuple(float(_wm(f, allw)) for f in allx.T)
    pool = float(np.clip(_wm(bp, w), 0, limit)) if len(w) else 0.0
    key = np.zeros(len(w), int)
    for j in use:
        key = key * 2 + (sub[:, j] > th[j])
    mass = w.sum() / 8
    co = []
    for j in range(2 ** len(use)):
        ix = key == j
        val = _wm(np.r_[bp[ix], pool], np.r_[w[ix], mass]) if ix.any() else pool
        if quadratic and ix.any():
            low, high = 0.0, limit
            thresholds = bp[ix]
            weights = w[ix]
            for _ in range(55):
                mid = (low + high) / 2
                deriv = 2 * weights[thresholds <= mid].sum() - weights.sum() + mass * (mid - pool)
                if deriv < 0:
                    low = mid
                else:
                    high = mid
            val = (low + high) / 2
        co.append(float(np.clip(val, 0, limit)))
    return ContextCalibration(th, tuple(co), pool, use, float(limit))
