"""Command line for synthetic checks, blocked audits and paired endpoints."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import threadpoolctl

from . import (
    Cohort,
    Config,
    __version__,
    aggregate_libraries,
    contrast_metrics,
    decompose,
    evaluate,
    paired_contrasts,
    prepare,
    read_panels,
    score_libraries,
)
from .budget import contrast_budget
from .data import read_rows, write_rows
from .demo import make_demo


def _digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def _audit(a, d, meta):
    cfg = Config(a.features, a.dimensions, a.neighbors, a.seed, a.ridge)
    scopes = ("study", "tissue") if a.scope == "both" else (a.scope,)
    if a.crossed and a.scope != "both":
        raise ValueError("--crossed requires --scope both")
    meta.update(
        config=asdict(cfg),
        scopes=scopes,
        crossed=a.crossed,
        threads=a.threads,
        min_arm=a.min_arm,
        inputs={
            name: _digest(a.input / name) for name in ("cells.tsv", "genes.tsv", "counts.npz")
        },
        panels=_digest(a.panels),
    )
    data = prepare(Cohort.load(a.input), read_panels(a.panels), a.min_arm)
    meta["panel_order"] = data.panels
    write_rows(d / "coverage.tsv", data.coverage)
    manifest = []
    lib = []
    feats = []
    for scope in scopes:
        for v in evaluate(data, cfg, scope, a.crossed, a.threads):
            label = f"run{len(manifest) + 1:04d}"
            state = {
                "run": label,
                "scope": v.scope,
                "held": v.held_out,
                "train": len(v.train),
                "reference": len(v.reference),
                "n_test": len(v.query),
                "model_hash": v.model_hash,
            }
            for name, idx in (("train", v.train), ("reference", v.reference), ("query", v.query)):
                state[name + "_studies"] = json.dumps(sorted(set(data.obs["study"][idx])))
            manifest.append(state)
            for m, p in v.predictions.items():
                lib.extend(
                    dict(scope=v.scope, held=v.held_out, **r)
                    for r in score_libraries(data, v.query, p, m)
                )
            feats.extend(
                {"run": label, "rank": i, "gene": g} for i, g in enumerate(v.features, 1)
            )
            if a.save_arrays:
                np.savez_compressed(
                    d / (label + ".npz"),
                    train=v.train,
                    reference=v.reference,
                    query=v.query,
                    neighbors=v.neighbors,
                    **v.predictions,
                )
    for name, rows in (
        ("folds", manifest),
        ("libraries", lib),
        ("features", feats),
        ("studies", aggregate_libraries(lib)),
    ):
        write_rows(d / (name + ".tsv"), rows)
    if a.crossed:
        write_rows(d / "effects.tsv", decompose(lib))


def _pairs(a, d, meta):
    rows = read_rows(a.input)
    if not {"donor", "region", "observed", "predicted"} <= set(rows[0]):
        raise ValueError("pairs needs donor, region, observed, predicted")
    meta.update(input_sha256=_digest(a.input), positive=a.positive, negative=a.negative)
    if any(r["region"] not in (a.positive, a.negative) for r in rows):
        raise ValueError("unexpected region")
    ids, delta, excluded = paired_contrasts(
        [[r["observed"], r["predicted"]] for r in rows],
        [r["donor"] for r in rows],
        [r["region"] for r in rows],
        a.positive,
        a.negative,
    )
    if not len(ids):
        raise ValueError("no complete pairs")
    write_rows(
        d / "donors.tsv",
        [
            {"donor": k, "observed": x, "predicted": y}
            for k, (x, y) in zip(ids, delta, strict=True)
        ],
    )
    write_rows(d / "contrasts.tsv", [dict(excluded=len(excluded), **contrast_metrics(*delta.T))])
    write_rows(d / "error_budget.tsv", [{k: v[0] for k, v in contrast_budget(*delta.T).items()}])
    meta["incomplete"] = excluded


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scpathaudit", description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    demo = sub.add_parser("demo", help="Generate and run a small artificial audit")
    audit = sub.add_parser("audit", help="Audit aligned count matrices")
    pairs = sub.add_parser(
        "pairs", help="Score donor-paired regional differences for a single endpoint"
    )
    for p in (demo, audit, pairs):
        p.add_argument(
            "--out", type=Path, required=True, help="New directory. Existing paths are protected."
        )
    for p in (audit, pairs):
        p.add_argument("--input", type=Path, required=True)
    pairs.add_argument("--positive", required=True)
    pairs.add_argument("--negative", required=True)
    audit.add_argument("--panels", type=Path, required=True)
    audit.add_argument("--scope", choices=("study", "tissue", "both"), default="study")
    audit.add_argument(
        "--crossed", action="store_true", help="Require nested studies and both scopes"
    )
    audit.add_argument(
        "--save-arrays", action="store_true", help="Retain cell-level indices and predictions"
    )
    for k, v in asdict(Config()).items():
        audit.add_argument("--" + k, type=type(v), default=v)
    audit.add_argument("--threads", type=int, default=1)
    audit.add_argument("--min-arm", type=int, default=2)
    a = parser.parse_args(argv)
    meta = {
        "scpathaudit": __version__,
        "command": a.cmd,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }
    try:
        out = a.out.absolute()
        if out.exists() or out.is_symlink():
            raise ValueError("output already exists")
        out.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            d = Path(tmp) / "run"
            d.mkdir()
            if a.cmd == "demo":
                a.input = make_demo(d / "input")
                a.panels = a.input / "panels.tsv"
                a.features = 40
                a.dimensions = 8
                a.neighbors = 10
                a.ridge = 1.0
                a.seed = Config().seed
                a.scope = "both"
                a.crossed = True
                a.save_arrays = False
                a.threads = 1
                a.min_arm = 2
            if a.cmd == "pairs":
                _pairs(a, d, meta)
            else:
                _audit(a, d, meta)
            meta["results"] = {p.name: _digest(p) for p in sorted(d.iterdir()) if p.is_file()}
            (d / "run.json").write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
            )
            if out.exists():
                raise ValueError("output already exists")
            d.rename(out)
    except (ValueError, OSError, KeyError, np.linalg.LinAlgError) as e:
        parser.error(str(e))
    print(f"Completed {a.cmd} in {out}")


if __name__ == "__main__":
    main()
