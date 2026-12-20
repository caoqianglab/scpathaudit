"""Validated cell metadata, sparse counts and disjoint prediction targets."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

REQUIRED = ("cell", "study", "tissue", "donor", "library")


def read_rows(path):
    """Read UTF-8 TSV. Duplicate and unnamed columns are rejected."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        cols = reader.fieldnames or []
        if not cols or "" in cols or len(set(cols)) != len(cols):
            raise ValueError(f"invalid TSV header in {path}")
        rows = list(reader)
        if not rows or any(None in r or None in r.values() for r in rows):
            raise ValueError(f"empty or ragged TSV in {path}")
        return rows


def write_rows(path, rows):
    """Write dictionaries with the same schema. Missing metrics are empty."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"no rows for {path}")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: ("" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v)
                    for k, v in row.items()
                }
            )


def _strings(values, name):
    a = np.asarray(values, dtype=object)
    if (
        a.ndim != 1
        or len(a) == 0
        or any(
            not isinstance(v, str)
            or not v.strip()
            or v.strip() != v
            or any(j in v for j in "\t\r\n")
            for v in a
        )
    ):
        raise ValueError(f"{name} requires nonempty, trimmed string identifiers")
    return a


def _cols(rows):
    return {k: [r[k] for r in rows] for k in rows[0]}


def read_panels(path):
    """Return signed marker sets from a panel/gene/weight TSV."""
    p = {}
    for row in read_rows(path):
        try:
            name, g, w = row["panel"], row["gene"], float(row["weight"])
        except KeyError as e:
            raise ValueError("panels.tsv needs panel, gene, weight") from e
        if g in p.setdefault(name, {}):
            raise ValueError(f"duplicate gene {g} in {name}")
        p[name][g] = w
    return p


@dataclass
class Cohort:
    """Cells by genes. Gene and donor keys must already be harmonized."""

    counts: sparse.csr_matrix
    genes: np.ndarray
    obs: dict

    def __post_init__(self):
        self.genes = _strings(self.genes, "genes")
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("duplicate genes")
        self.obs = {k: np.asarray(v, dtype=object) for k, v in self.obs.items()}
        for k in REQUIRED:
            if k not in self.obs:
                raise ValueError(f"missing column: {k}")
            self.obs[k] = _strings(self.obs[k], k)
        n = len(self.obs["cell"])
        if any(a.shape != (n,) for a in self.obs.values()):
            raise ValueError("metadata length mismatch")
        if len(set(self.obs["cell"])) != n:
            raise ValueError("duplicate cell IDs")
        seen = {}
        for lib, study, tissue, donor in zip(
            *(self.obs[k] for k in ("library", "study", "tissue", "donor")), strict=True
        ):
            if seen.setdefault(lib, (study, tissue, donor)) != (study, tissue, donor):
                raise ValueError(f"library {lib} must have a unique study, tissue and donor")
        x = sparse.csr_matrix(self.counts)
        if x.shape != (n, len(self.genes)):
            raise ValueError("expected cell-by-gene count matrix")
        if (
            x.dtype.kind not in "iuf"
            or not np.isfinite(x.data).all()
            or (x.data < 0).any()
            or (x.dtype.kind == "f" and np.any(x.data != np.floor(x.data)))
        ):
            raise ValueError("counts must be nonnegative finite integers")
        if not x.has_canonical_format:
            raise ValueError("use canonical CSR without duplicate indices")
        if np.any(x.data == 0):
            x = x.copy()
            x.eliminate_zeros()
        self.counts = x

    @classmethod
    def load(cls, folder, gene_column="symbol"):
        """Load counts.npz, cells.tsv, genes.tsv from one folder."""
        d = Path(folder)
        g = read_rows(d / "genes.tsv")
        if gene_column not in g[0]:
            raise ValueError(f"missing gene column {gene_column}")
        return cls(
            sparse.load_npz(d / "counts.npz"),
            [r[gene_column] for r in g],
            _cols(read_rows(d / "cells.tsv")),
        )

    @classmethod
    def from_anndata(cls, adata, layer="counts"):
        """Use an AnnData-like object in memory. Pass layer=None to use X."""
        x = adata.X if layer is None else adata.layers[layer]
        meta = {k: adata.obs[k].tolist() for k in adata.obs.columns}
        meta.setdefault("cell", list(adata.obs_names))
        return cls(x, list(adata.var_names), meta)


@dataclass
class Prepared:
    """Row-local normalization only. No across-cell statistic has been fitted."""

    x: sparse.csr_matrix
    genes: np.ndarray
    obs: dict
    y: np.ndarray
    panels: tuple
    technical: np.ndarray
    coverage: list


def prepare(cohort: Cohort, panels: Mapping[str, Mapping[str, float]], min_arm=2):
    """Reserve the union of panel genes and score the two signs separately.

    Each sign is an equally weighted mean of log1p(10,000 * count / D).
    D uses all non-target counts. Presence means assayed, not detected.
    """
    if not panels or not isinstance(min_arm, int) or min_arm < 1:
        raise ValueError("need panels and a positive integer min_arm")
    lookup = {g: i for i, g in enumerate(cohort.genes)}
    keep = np.ones(len(lookup), bool)
    specs = []
    coverage = []
    _strings(list(panels), "panels")
    for name, h in panels.items():
        _strings(list(h), "panel genes")
        if not set(h.values()).issubset({-1, 1}):
            raise ValueError("weight must be -1 or 1")
        arms = []
        for sign in (1, -1):
            requested = [k for k, w in h.items() if w == sign]
            if not requested:
                continue
            available = [lookup[k] for k in requested if k in lookup]
            if len(available) < min_arm:
                raise ValueError(f"{name} sign {sign} has fewer than {min_arm} measured genes")
            keep[available] = False
            arms.append((sign, available))
            coverage.append(
                {
                    "panel": name,
                    "weight": sign,
                    "requested": len(requested),
                    "measured": len(available),
                    "missing": "|".join(g for g in requested if g not in lookup),
                }
            )
        specs.append(arms)
    if not keep.any():
        raise ValueError("no non-target genes")
    x = cohort.counts[:, keep].astype("float32", copy=False)
    den = np.asarray(x.sum(axis=1, dtype=np.float64)).ravel()
    if (den <= 0).any():
        raise ValueError("zero non-target library size in at least one cell")
    scale = 1e4 / den
    y = np.zeros((len(den), len(panels)))
    for j, arms in enumerate(specs):
        for sign, g in arms:
            y[:, j] += sign * np.log1p(cohort.counts[:, g].toarray() * scale[:, None]).mean(
                axis=1
            )
    for start in range(0, len(den), 512):
        end = min(len(den), start + 512)
        sl = slice(x.indptr[start], x.indptr[end])
        x.data[sl] *= np.repeat(
            scale[start:end].astype("float32"), np.diff(x.indptr[start : end + 1])
        )
    np.log1p(x.data, out=x.data)
    return Prepared(
        x,
        cohort.genes[keep],
        cohort.obs,
        y,
        tuple(panels),
        np.c_[den, np.diff(x.indptr)],
        coverage,
    )
