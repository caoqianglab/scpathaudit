"""Public, training-only comparison of integrated reference maps."""

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .adapters import _unit, fit_reference
from .data import Cohort, prepare
from .engine import Config, fit_projection, folds, readout
from .scvi_adapter import SCVIConfig, fit_scvi


@dataclass
class IntegratedFold:
    scope: str
    held_out: str
    method: str
    train: np.ndarray
    query: np.ndarray
    selected: np.ndarray
    neighbors: np.ndarray
    predicted: np.ndarray
    train_z: np.ndarray
    query_z: np.ndarray
    projection_hash: str


def integrated_folds(
    cohort: Cohort,
    panels,
    *,
    config=None,
    scope="study",
    methods=("pca", "unit"),
    held_out=None,
    map_k=30,
    scvi_config=None,
    threads=1,
    min_arm=2,
    harmony_clusters=50,
    scanorama_knn=20,
):
    """Predict masked panels from training neighbors in several coordinates.

    Training studies are batch labels. Test donors are purged before fitting.
    Tests are never passed to an integrator's fit function. Return indices in
    global cohort order. Only the scVI adapter requires raw selected counts.
    Use score_libraries on a separately prepared object to measure performance.
    """
    config = Config() if config is None else config
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("invalid thread count")
    methods = tuple(methods)
    if (
        not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= {"pca", "unit", "harmony", "scanorama", "scvi"}
    ):
        raise ValueError("choose unique methods from pca, unit, harmony, scanorama, scvi")
    data = prepare(cohort, panels, min_arm=min_arm)
    lookup = {g: i for i, g in enumerate(cohort.genes)}
    reserved = set().union(*(set(v) for v in panels.values()))
    if scope not in ("study", "tissue") or (
        held_out is not None and held_out not in data.obs[scope]
    ):
        raise ValueError("unknown scope or held-out group")
    for fold in folds(data, scope):
        if held_out is not None and fold.name != held_out:
            continue
        t = fold.train
        q = fold.test
        with threadpool_limits(limits=threads):
            proj = fit_projection(data, t, config)
            zt = proj.transform(data, t)
            zq = proj.transform(data, q)
            features = proj.genes[proj.selected]
            batch = data.obs["study"][t]
        for m in methods:
            if m == "scvi":
                cfg = scvi_config or SCVIConfig(
                    latent=config.dimensions, seed=config.seed, threads=threads
                )
                if cfg.latent != config.dimensions:
                    raise ValueError("scVI dimensions do not match")
                j = np.array([lookup[g] for g in features])
                x = cohort.counts[:, j].tocsr()
                x.sort_indices()
                model = fit_scvi(x[t], features, batch, cfg, excluded=reserved)
                before = model.fingerprint()
                u = model.transform(x[t], features)
                v = model.transform(x[q], features)
                if before != model.fingerprint():
                    raise RuntimeError("query changed fitted state")
            else:
                with threadpool_limits(limits=threads):
                    if m == "pca":
                        u, v = zt, zq
                    elif m == "unit":
                        u, v = _unit(zt), _unit(zq)
                    else:
                        ref = fit_reference(
                            zt,
                            batch,
                            m,
                            seed=config.seed,
                            clusters=harmony_clusters,
                            knn=scanorama_knn,
                        )
                        u, v = ref.corrected, ref.project(zq, map_k)
            z = np.full((len(data.y), config.dimensions), np.nan)
            z[t] = u
            z[q] = v
            with threadpool_limits(limits=threads):
                pred, idx = readout(data, z, t, q, config, include_ridge=False)
            yield IntegratedFold(
                scope,
                fold.name,
                m,
                t.copy(),
                q.copy(),
                features.copy(),
                idx,
                pred["knn"],
                z[t],
                z[q],
                proj.fingerprint(),
            )
