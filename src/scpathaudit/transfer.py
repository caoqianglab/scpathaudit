"""Restricted prediction on a new study before any query response is used."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from .data import Cohort, prepare
from .engine import Config, fit_projection, readout

DEFAULT_CONFIG = Config()


@dataclass
class Transfer:
    predictions: dict
    neighbors: np.ndarray
    features: np.ndarray
    model_hash: str
    panels: tuple


def transfer(
    train: Cohort,
    query: Cohort,
    panels,
    config=DEFAULT_CONFIG,
    *,
    exclude_tissue=False,
    min_arm=2,
    threads=1,
):
    """Freeze preprocessing and fit on the training cohort, then predict.

    Require disjoint study, donor, library and cell identifiers. The caller
    supplies harmonized ordered gene names and a measured feature universe.
    Query target counts are physically removed before the normalization step.
    Returned neighbor indices refer to the supplied training cohort.
    """
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be positive")
    if not np.array_equal(train.genes, query.genes):
        raise ValueError("ordered gene sets differ")
    for field in ("study", "donor", "library", "cell") + (("tissue",) if exclude_tissue else ()):
        if set(train.obs[field]) & set(query.obs[field]):
            raise ValueError(f"shared {field} identifiers")
    targets = set().union(*(set(h) for h in panels.values()))
    mask = np.array([g not in targets for g in query.genes], dtype=np.int8)
    unseen = query.counts.multiply(mask[None, :]).tocsr()
    unseen.eliminate_zeros()
    n = train.counts.shape[0]
    both = Cohort(
        sparse.vstack([train.counts, unseen], format="csr"),
        train.genes,
        {
            k: np.concatenate([train.obs[k], query.obs[k]])
            for k in ("study", "tissue", "donor", "library", "cell")
        },
    )
    data = prepare(both, panels, min_arm)
    data.y[n:] = np.nan
    t = np.arange(n)
    q = np.arange(n, len(data.y))
    with threadpool_limits(limits=threads):
        model = fit_projection(data, t, config)
        z = model.transform(data, np.arange(len(data.y)))
        pred, nb = readout(data, z, t, q, config)
    return Transfer(pred, nb, model.genes[model.selected], model.fingerprint(), data.panels)
