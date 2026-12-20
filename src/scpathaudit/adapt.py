"""Training-only gene blocks and a bounded, pairwise residual adjustment."""

from dataclasses import dataclass
import hashlib
import numpy as np

from .data import _strings


@dataclass(frozen=True)
class Adjustment:
    """An interval of proxy residuals, an accepted step, and a corrected contrast."""

    low: np.ndarray
    high: np.ndarray
    step: np.ndarray
    corrected: np.ndarray


def adjust_contrast(base, proposals, *, budget=0.5):
    """Use the consensus component of three proxy residuals along the last axis.

    No target, outcome or group labels enter this operation. The interval is a
    range of proposals, not a prediction interval with nominal coverage.
    """
    base = np.asarray(base, dtype=float)
    x = np.asarray(proposals, dtype=float)
    if x.shape != base.shape + (3,) or not base.size:
        raise ValueError("Supply exactly three proposals per base contrast")
    if (
        not np.isscalar(budget)
        or not np.isrealobj(budget)
        or not np.isfinite(base).all()
        or not np.isfinite(x).all()
        or not 0 <= budget < 1
    ):
        raise ValueError("Require finite data and a budget in [0,1)")
    lo, hi = x.min(-1), x.max(-1)
    limit = np.minimum(budget * np.abs(base), np.nextafter(np.abs(base), 0))
    step = np.clip(np.clip(np.zeros_like(base), lo, hi), -limit, limit)
    with np.errstate(over="ignore"):
        corrected = base + step
    if not np.isfinite(corrected).all():
        raise ValueError("Overflow in corrected contrast")
    return Adjustment(lo, hi, step, corrected)


@dataclass(frozen=True)
class ShadowBridge:
    """Three fitted linear readouts, each on a different subset of non-target genes."""

    genes: tuple
    block: np.ndarray
    weights: np.ndarray

    def transform(self, x, genes):
        """Map a dense or sparse log-expression matrix to rows × axes × 3 proxies."""
        if (
            getattr(x, "ndim", 0) != 2
            or tuple(genes) != self.genes
            or x.shape[1] != len(self.genes)
        ):
            raise ValueError("Ordered non-target genes do not match the bridge")
        out = np.stack(
            [x[:, self.block == k] @ self.weights[self.block == k] for k in range(3)], axis=-1
        )
        if not np.isfinite(out).all():
            raise ValueError("Proxies must be finite")
        return out


def fit_shadow(x, y, genes, study, *, embedding_genes, targets, penalty=0.1):
    """Learn three proxies on training-library means centered within each study.

    x is a dense array of library means on the non-target log expression scale.
    y is a dense array of panel means for the same *training* libraries.
    embedding_genes excludes the fitted embedding features from all three blocks.
    """
    genes = tuple(_strings(genes, "genes"))
    s = _strings(study, "study")
    x = np.array(x, dtype=float, copy=True)
    y = np.array(y, dtype=float, copy=True)
    if x.shape != (len(s), len(genes)) or y.ndim != 2 or len(y) != len(s) or y.shape[1] == 0:
        raise ValueError("Misaligned training arrays")
    if (
        not np.isscalar(penalty)
        or not np.isrealobj(penalty)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("Require finite training values and positive ridge penalty")
    if len(set(genes)) != len(genes) or set(targets).intersection(genes):
        raise ValueError("Duplicate genes or inclusion of reserved targets")
    emb = set(embedding_genes)
    if not emb.issubset(genes) or len(genes) - len(emb) < 3:
        raise ValueError("Invalid embedding or insufficient shadow genes")
    for sid in np.unique(s):
        ix = s == sid
        x[ix] -= x[ix].mean(0)
        y[ix] -= y[ix].mean(0)
    order = sorted(
        [j for j, g in enumerate(genes) if g not in emb],
        key=lambda j: hashlib.sha256(genes[j].encode()).digest(),
    )
    block = np.full(len(genes), -1, dtype=np.int8)
    block[order] = np.arange(len(order)) % 3
    weights = np.zeros((len(genes), y.shape[1]))
    for k in range(3):
        a = x[:, block == k]
        with np.errstate(over="ignore", invalid="ignore"):
            gram = a @ a.T
        ridge = penalty * np.trace(gram) / len(gram)
        if not np.isfinite(gram).all() or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("Missing within-study variation for a block")
        weights[block == k] = a.T @ np.linalg.solve(gram + ridge * np.eye(len(gram)), y)
    if not np.isfinite(weights).all():
        raise ValueError("Nonfinite ridge solution")
    for u in block, weights:
        u.setflags(write=False)
    return ShadowBridge(genes, block, weights)
