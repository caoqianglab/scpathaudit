"""Command line for optional integrations with one fixed readout."""

import argparse
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import (
    Cohort,
    Config,
    __version__,
    aggregate_libraries,
    integrated_folds,
    prepare,
    read_panels,
    score_libraries,
)
from .cli import _digest
from .data import write_rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="scpathaudit-compare")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--panels", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scope", choices=["study", "tissue"], default="study")
    p.add_argument("--held-out")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["pca", "unit", "harmony", "scanorama", "scvi"],
        default=["pca", "unit"],
    )
    for k, v in asdict(Config()).items():
        if k != "ridge":
            p.add_argument("--" + k, type=int, default=v)
    p.add_argument("--map-k", type=int, default=30)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--save-arrays", action="store_true")
    a = p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():
        p.error("choose a new output directory")
    try:
        cfg = Config(
            features=a.features, dimensions=a.dimensions, neighbors=a.neighbors, seed=a.seed
        )
        cohort = Cohort.load(a.input)
        panels = read_panels(a.panels)
        actual = prepare(cohort, panels)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=a.out.parent) as tmp:
            d = Path(tmp) / "run"
            d.mkdir()
            rows = []
            fits = []
            labels = []
            for i, f in enumerate(
                integrated_folds(
                    cohort,
                    panels,
                    config=cfg,
                    scope=a.scope,
                    methods=a.methods,
                    held_out=a.held_out,
                    map_k=a.map_k,
                    threads=a.threads,
                ),
                1,
            ):
                name = f"fit{i:04d}"
                rows.extend(
                    dict(scope=f.scope, held=f.held_out, **r)
                    for r in score_libraries(actual, f.query, f.predicted, f.method)
                )
                fits.append(
                    dict(
                        id=name,
                        scope=f.scope,
                        held=f.held_out,
                        method=f.method,
                        train=len(f.train),
                        query=len(f.query),
                        pca_hash=f.projection_hash,
                    )
                )
                labels.extend(dict(id=name, rank=j, gene=g) for j, g in enumerate(f.selected, 1))
                if a.save_arrays:
                    np.savez_compressed(
                        d / (name + ".npz"),
                        train=f.train,
                        query=f.query,
                        predicted=f.predicted,
                        neighbors=f.neighbors,
                        train_z=f.train_z,
                        query_z=f.query_z,
                    )
            for stem, lst in [
                ("studies", aggregate_libraries(rows)),
                ("libraries", rows),
                ("folds", fits),
                ("features", labels),
                ("coverage", actual.coverage),
            ]:
                write_rows(d / (stem + ".tsv"), lst)
            optional = {"scvi": "scvi-tools", "scanorama": "scanorama", "harmony": "harmonypy"}
            deps = ["numpy", "scipy", "threadpoolctl"] + [
                optional[m] for m in a.methods if m in optional
            ]
            metadata = dict(
                scpathaudit=__version__,
                python=platform.python_version(),
                versions={m: version(m) for m in deps},
                methods=a.methods,
                scope=a.scope,
                held=a.held_out,
                config=asdict(cfg),
                map_k=a.map_k,
                threads=a.threads,
                panels=_digest(a.panels),
                panel_order=actual.panels,
                inputs={
                    n: _digest(a.input / n) for n in ["genes.tsv", "counts.npz", "cells.tsv"]
                },
                output={f.name: _digest(f) for f in sorted(d.iterdir())},
            )
            (d / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            if a.out.exists():
                raise ValueError("output already exists")
            d.rename(a.out)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        p.error(str(exc))
    print(f"Completed {len(fits)} comparisons in {a.out}")


if __name__ == "__main__":
    main()
