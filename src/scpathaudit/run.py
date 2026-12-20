"""Validation folds and source-withdrawal experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits

from .data import Prepared
from .engine import Config, fit_projection, folds, readout

DEFAULT_CONFIG = Config()


@dataclass
class Evaluation:
    """Global row indices allow exact lineage checks for each prediction."""

    scope: str
    held_out: str
    train: np.ndarray
    reference: np.ndarray
    query: np.ndarray
    predictions: dict
    neighbors: np.ndarray
    features: np.ndarray
    model_hash: str


def evaluate(
    data: Prepared, config: Config = DEFAULT_CONFIG, scope="study", crossed=False, threads=1
):
    """Yield predictions for whole-group holdouts.

    The optional mixed-reference cells are diagnostics only. They do not
    count as strict leave-one-tissue-out results.
    """
    if not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be positive")
    obs = data.obs
    if crossed:
        for s in set(obs["study"]):
            if len(set(obs["tissue"][obs["study"] == s])) != 1:
                raise ValueError("crossed analysis requires studies nested within tissues")
        studies = {f.name: f for f in folds(data, "study")}
        tissues = {f.name: f for f in folds(data, "tissue")}
    for fold in folds(data, scope):
        with threadpool_limits(limits=threads):
            fit = fit_projection(data, fold.train, config)
            z = fit.transform(data, np.arange(len(data.y)))
            selected = fit.genes[fit.selected]
            fingerprint = fit.fingerprint()

        def score(
            label,
            held,
            ref,
            q,
            full,
            *,
            fold=fold,
            z=z,
            selected=selected,
            fingerprint=fingerprint,
        ):
            if set(obs["donor"][fold.train]) & set(obs["donor"][q]):
                raise ValueError("donor leakage in projection")
            with threadpool_limits(limits=threads):
                yhat, nb = readout(data, z, ref, q, config, include_ridge=full)
            return Evaluation(label, held, fold.train, ref, q, yhat, nb, selected, fingerprint)

        yield score(scope, fold.name, fold.train, fold.test, True)
        if not crossed:
            continue
        if scope == "study":
            tissue = obs["tissue"][fold.test[0]]
            yield score(
                "study_fit_other_tissue_ref", fold.name, tissues[tissue].train, fold.test, False
            )
        else:
            for s in sorted(set(obs["study"][fold.test])):
                f = studies[s]
                yield score("tissue_fit_other_study_ref", s, f.train, f.test, False)
