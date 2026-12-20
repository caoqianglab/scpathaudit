"""Deterministic artificial data for installation and API checks."""

from pathlib import Path

import numpy as np
from scipy import sparse

from .data import write_rows


def make_demo(folder):
    """Write 288 synthetic cells with no real gene or study identifiers."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(8324)
    obs = []
    counts = []
    genes = [f"g{i:02d}" for i in range(80)]
    for study in range(4):
        shift = rng.normal(0, 0.18, len(genes))
        for subject in range(3):
            donor = f"S{study}-D{subject}"
            for region in ("left", "right"):
                library = f"{donor}-{region}"
                for i in range(12):
                    state = rng.normal() + 0.5 * (region == "right")
                    z = shift.copy()
                    z[:20:2] += 0.5 * state
                    z[1:20:2] -= 0.5 * state
                    z[22:42] += study // 2 * 0.35
                    counts.append(rng.poisson(np.exp(z)))
                    obs.append(
                        {
                            "cell": f"{library}-{i}",
                            "study": f"S{study}",
                            "tissue": f"T{study // 2}",
                            "donor": donor,
                            "library": library,
                            "region": region,
                        }
                    )
    sparse.save_npz(folder / "counts.npz", sparse.csr_matrix(np.asarray(counts, np.int32)))
    write_rows(folder / "genes.tsv", [{"symbol": g} for g in genes])
    write_rows(folder / "cells.tsv", obs)
    write_rows(
        folder / "panels.tsv",
        [{"panel": "example", "gene": g, "weight": (-1) ** i} for i, g in enumerate(genes[:6])],
    )
    return folder
