"""Fitted projections and strictly separated reference and query roles."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist

from .data import Prepared


@dataclass(frozen=True)
class Config:
    features: int = 2000
    dimensions: int = 30
    neighbors: int = 30
    seed: int = 20_261_220
    ridge: float = 1.0

    def __post_init__(self):
        a = (self.features, self.dimensions, self.neighbors, self.seed)
        if (
            not all(isinstance(v, int) and v > 0 for v in a[:3])
            or self.features < self.dimensions
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError(
                "require positive integer sizes, dimensions <= features and seed >= 0"
            )
        if not np.isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("ridge must be positive")


@dataclass(frozen=True)
class Fold:
    by: str
    name: str
    train: np.ndarray
    test: np.ndarray
    embargoed: np.ndarray


def folds(data: Prepared, by="study"):
    """Hold out a whole study or tissue. Purge all other rows of test donors."""
    if by not in {"study", "tissue"}:
        raise ValueError("by must be study or tissue")
    ids = data.obs[by]
    donor = data.obs["donor"]
    if len(set(ids)) < 2:
        raise ValueError("at least two groups are required")
    for key in sorted(set(ids)):
        q = ids == key
        blocked = np.isin(donor, np.unique(donor[q]))
        train = np.flatnonzero(~blocked)
        if not len(train):
            raise ValueError(f"empty training after donor purge for {key}")
        yield Fold(by, key, train, np.flatnonzero(q), np.flatnonzero(blocked & ~q))


def _indices(a, n):
    a = np.asarray(a)
    if (
        a.ndim != 1
        or a.dtype.kind not in "iu"
        or not len(a)
        or a.min() < 0
        or a.max() >= n
        or len(np.unique(a)) != len(a)
    ):
        raise ValueError("expected unique in-range row indices")
    return a


def _choose(data, train, count):
    # Equal-frequency bins remove the gross dependence of variance on abundance.
    p = data.x.shape[1]
    s = np.zeros(p)
    v = np.zeros(p)
    nn = np.zeros(p)
    for i in range(0, len(train), 512):
        x = data.x[train[i : i + 512]].astype(np.float64)
        s += x.sum(axis=0, dtype=np.float64).A1
        v += x.power(2).sum(axis=0, dtype=np.float64).A1
        nn += x.getnnz(axis=0)
    mean = s / len(train)
    var = np.maximum(v / len(train) - mean**2, 0)
    pool = np.flatnonzero((nn >= min(10, max(2, len(train) // 50))) & (var > 1e-9))
    if len(pool) < count:
        raise ValueError(f"requested {count} features, {len(pool)} variable genes eligible")
    scores = np.full(p, -np.inf)
    for group in np.array_split(
        pool[np.argsort(mean[pool], kind="stable")], min(20, max(1, len(pool) // 20))
    ):
        d = np.log(var[group] / mean[group])
        scores[group] = (d - d.mean()) / (d.std() + 1e-12)
    return np.argsort(-scores, kind="stable")[:count]


def _dense(data, rows, selected):
    result = np.empty((len(rows), len(selected)), np.float32)
    for i in range(0, len(rows), 384):
        part = rows[i : i + 384]
        result[i : i + len(part)] = data.x[part][:, selected].toarray()
    return result


@dataclass
class Projection:
    """A training-only fit. The target matrix is never used by fit_projection."""

    genes: np.ndarray
    selected: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    center: np.ndarray
    axes: np.ndarray

    def transform(self, data, indices):
        if not np.array_equal(self.genes, data.genes):
            raise ValueError("ordered non-target feature space differs from the fitted data")
        indices = _indices(indices, len(data.x.indptr) - 1)
        z = np.empty((len(indices), len(self.axes)))
        for i in range(0, len(indices), 512):
            x = _dense(data, indices[i : i + 512], self.selected)
            x -= self.mean
            x /= self.scale
            np.clip(x, -10, 10, out=x)
            z[i : i + len(x)] = (x - self.center) @ self.axes.T
        return z

    def fingerprint(self):
        h = sha256("\n".join(self.genes).encode())
        for a in (self.selected, self.mean, self.scale, self.center, self.axes):
            h.update(a.tobytes())
        return h.hexdigest()


def fit_projection(data: Prepared, train, config: Config):
    """Dispersion selection, clipped scaling and seeded randomized SVD."""
    train = _indices(train, data.x.shape[0])
    if len(train) <= config.dimensions:
        raise ValueError("too few training cells")
    sel = _choose(data, train, config.features)
    x = _dense(data, train, sel)
    m = x.mean(0, dtype=np.float64).astype("float32")
    sd = x.std(0, dtype=np.float64).astype("float32")
    sd[sd == 0] = 1
    x -= m
    x /= sd
    np.clip(x, -10, 10, out=x)
    center = x.mean(0)
    x -= center
    rng = np.random.default_rng(config.seed)
    r = min(min(x.shape), config.dimensions + 20)
    basis = np.linalg.qr(
        x @ rng.standard_normal((len(sel), r), dtype=np.float32), mode="reduced"
    )[0]
    for _ in range(4):
        basis = np.linalg.qr(x @ (x.T @ basis), mode="reduced")[0]
    _, singular, vt = np.linalg.svd(basis.T @ x, full_matrices=False)
    if singular[config.dimensions - 1] <= singular[0] * 1e-6:
        raise ValueError("requested dimensions exceed numerical training rank")
    return Projection(data.genes.copy(), sel, m, sd, center, vt[: config.dimensions].copy())


def nearest(z, reference, query, k, block=128):
    """Euclidean search, breaking boundary ties by input row number."""
    z = np.asarray(z)
    ref = np.sort(_indices(reference, len(z)))
    test = _indices(query, len(z))
    if np.intersect1d(ref, test).size:
        raise ValueError("query and reference overlap")
    if not 0 < k <= len(ref) or block <= 0:
        raise ValueError("invalid neighbor or block count")
    if (
        z.ndim != 2
        or z.shape[1] == 0
        or not np.isfinite(z[ref]).all()
        or not np.isfinite(z[test]).all()
    ):
        raise ValueError("expected finite two-dimensional coordinates")
    target = z[ref]
    out = np.empty((len(test), k), np.int32)
    for i in range(0, len(test), block):
        a = cdist(z[test[i : i + block]], target, "sqeuclidean")
        size = min(k + 1, len(ref))
        candidates = np.argpartition(a, size - 1, axis=1)[:, :size]
        di = np.take_along_axis(a, candidates, axis=1)
        order = np.lexsort((candidates, di), axis=1)
        loc = np.take_along_axis(candidates, order, axis=1)
        if size > k:
            ds = np.take_along_axis(a, loc, axis=1)
            for j in np.flatnonzero(ds[:, k - 1] == ds[:, k]):
                loc[j] = np.argsort(a[j], kind="stable")[:size]
        out[i : i + len(a)] = ref[loc[:, :k]]
    return out


def readout(data, z, reference, query, config, include_ridge=True):
    """Use only reference responses. Return predictions and actual neighbor rows."""
    z = np.asarray(z)
    ref = _indices(reference, len(z))
    q = _indices(query, len(z))
    if len(z) != len(data.y):
        raise ValueError("coordinate and data lengths differ")
    donors = data.obs["donor"]
    if set(donors[ref]) & set(donors[q]):
        raise ValueError("donor leakage in reference")
    nb = nearest(z, ref, q, config.neighbors)
    predictions = {"knn": data.y[nb].mean(axis=1)}
    if include_ridge:
        xc = z[ref].mean(axis=0)
        yc = data.y[ref].mean(axis=0)
        x = z[ref] - xc
        beta = np.linalg.solve(
            x.T @ x + config.ridge * np.eye(x.shape[1]), x.T @ (data.y[ref] - yc)
        )
        predictions["ridge"] = (z[q] - xc) @ beta + yc
        predictions["mean"] = np.broadcast_to(yc, (len(q), len(yc))).copy()
    return predictions, nb
