"""Training-only integration and frozen out-of-sample maps.

These extensions use the named packages for reference correction. The local
displacement map is an explicit adapter, separate from their native APIs.
"""

from dataclasses import dataclass

import numpy as np

from .data import _strings
from .engine import nearest


def _coords(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected nonempty, finite embedding")
    return x


def _unit(x):
    d = np.linalg.norm(x, axis=1, keepdims=True)
    if (d == 0).any():
        raise ValueError("unit projection requires nonzero rows")
    return x / d


@dataclass(frozen=True)
class ReferenceMap:
    """Map queries by the mean displacement of training neighbors."""

    source: np.ndarray
    corrected: np.ndarray
    normalize: bool = False

    def __post_init__(self):
        a, b = _coords(self.source).copy(), _coords(self.corrected).copy()
        if a.shape != b.shape:
            raise ValueError("source and corrected coordinates do not align")
        if self.normalize and not np.allclose(np.linalg.norm(a, axis=1), 1):
            raise ValueError("reference source must contain unit rows when normalize=True")
        a.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "source", a)
        object.__setattr__(self, "corrected", b)

    def project(self, query, k=30):
        """Return projected query coordinates without changing the reference."""
        return self.project_many(query, [k])[k]

    def project_many(self, query, sizes=(10, 30, 90)):
        """Compute several maps using one training-neighbor search."""
        x = _coords(query)
        if x.shape[1] != self.source.shape[1]:
            raise ValueError("dimension mismatch")
        if self.normalize:
            x = _unit(x)
        sizes = tuple(sizes)
        n = len(self.source)
        if not sizes or not all(type(k) is int and 0 < k <= n for k in sizes):
            raise ValueError("invalid map width")
        idx = nearest(
            np.vstack([self.source, x]), np.arange(n), np.arange(n, n + len(x)), max(sizes)
        )
        delta = self.corrected - self.source
        return {k: x + delta[idx[:, :k]].mean(axis=1) for k in sizes}


def fit_reference(train, batch, method, *, seed=20_261_220, clusters=50, theta=1.0, knn=20):
    """Fit an optional integration backend to *training PCs only*.

    harmony uses harmonypy 0.0.10. scanorama uses its assembly step on
    unit-length PCs. Only training study labels are accepted here.
    """
    z = _coords(train).copy()
    b = _strings(batch, "batch").astype(str)
    if len(b) != len(z) or len(set(b)) < 2:
        raise ValueError("require two or more aligned training batches")
    state = np.random.get_state()
    import random

    py_state = random.getstate()
    try:
        np.random.seed(seed)
        random.seed(seed)
        if method == "harmony":
            import harmonypy as hm
            import pandas as pd

            if not 2 <= clusters < len(z) or z.shape[0] == z.shape[1]:
                raise ValueError("invalid reference size")
            h = hm.run_harmony(
                z.copy(),
                pd.DataFrame({"study": b}),
                vars_use=["study"],
                random_state=seed,
                theta=theta,
                lamb=1.0,
                sigma=0.1,
                nclust=clusters,
                max_iter_harmony=15,
                max_iter_kmeans=20,
                verbose=False,
            )
            u = np.asarray(h.Z_corr)
            if u.shape == z.T.shape:
                u = u.T
            return ReferenceMap(z, u)
        if method == "scanorama":
            from scanorama.scanorama import assemble

            source = _unit(z)
            ix = [np.flatnonzero(b == v) for v in sorted(set(b))]
            if knn < 1 or any(len(i) < knn for i in ix):
                raise ValueError("insufficient cells in batch")
            res = assemble(
                [source[j].copy() for j in ix],
                knn=knn,
                sigma=15,
                alpha=0.1,
                approx=False,
                batch_size=128,
                verbose=False,
            )
            if len(res) != len(ix):
                raise ValueError("assembly lost a batch")
            corrected = np.empty_like(z)
            for j, a in zip(ix, res, strict=True):
                if a.shape != corrected[j].shape:
                    raise ValueError("assembly changed batch dimensions")
                corrected[j] = a
            return ReferenceMap(source, corrected, True)
        raise ValueError("method must be harmony or scanorama")
    finally:
        np.random.set_state(state)
        random.setstate(py_state)
