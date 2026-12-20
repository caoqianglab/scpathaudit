"""Exact method-label permutations for reported use versus expression recovery."""
from __future__ import annotations

import argparse
import csv
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def association(counts, skill):
    """Compare three to eight matched methods. Do not expand counts into rows."""
    x, y = np.asarray(counts, dtype=float), np.asarray(skill, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or not 3 <= len(x) <= 8:
        raise ValueError("Expected 3 to 8 matched methods")
    if not (np.isfinite(x).all() and np.isfinite(y).all() and (x > 0).all()):
        raise ValueError("Use positive counts or weights and finite scores")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Ranks must vary in both columns")
    a = rankdata(x) - (len(x) + 1) / 2
    b = rankdata(y) - (len(x) + 1) / 2
    ix = np.array(list(permutations(range(len(x)))))
    distribution = (a[ix] @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    rho = distribution[0]
    extreme = int((np.round(abs(distribution), 12) >= round(abs(rho), 12)).sum())
    advantage = np.average(y, weights=x) - y.mean()
    da = (x[ix] @ y) / x.sum() - y.mean()
    return dict(methods=len(x), rho=float(rho), permutations=len(ix), extreme=extreme,
                p_reference=extreme / len(ix), advantage=float(advantage),
                advantage_reference_p=float(np.mean(abs(da) >= abs(advantage) - 1e-12)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--input", type=Path, help="UTF-8 TSV with method, count, skill")
    g.add_argument("--demo", action="store_true", help="Use synthetic method scores")
    args = p.parse_args()
    try:
        if args.demo:
            x, y = [32, 20, 20, 6], [0.25, 0.6, 0.4, 0.1]
        else:
            with args.input.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t", strict=True)
                if reader.fieldnames != ["method", "count", "skill"]:
                    p.error("Expected method, count, skill in that order")
                rows = list(reader)
            labels = {(r["method"] or "").strip() for r in rows}
            if "" in labels or len(labels) != len(rows) or any(
                None in row or None in row.values() for row in rows
            ):
                p.error("Check row length and unique nonempty methods")
            x = [float(r["count"]) for r in rows]
            y = [float(r["skill"]) for r in rows]
        print(json.dumps(association(x, y), allow_nan=False, indent=2))
    except (ValueError, OSError, csv.Error) as err:
        p.error(str(err))


if __name__ == "__main__":
    main()
