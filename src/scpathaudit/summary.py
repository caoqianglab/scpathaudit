"""Library to donor aggregation and factorial contrasts."""

from collections import defaultdict

import numpy as np

from .metrics import factorial_effects

CORNERS = ("study", "study_fit_other_tissue_ref", "tissue_fit_other_study_ref", "tissue")


def _mean(values):
    x = np.array([float(v) for v in values if v != ""], float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def aggregate_libraries(rows):
    """Within scope, study, method and panel, average libraries before donors.

    Missing scores are omitted separately by metric and counts returned.
    One row per unique library, scope, method and panel is required.
    """
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in rows:
        unit = tuple(r[k] for k in ("scope", "method", "panel", "library"))
        if unit in seen:
            raise ValueError("duplicate library row")
        seen.add(unit)
        key = tuple(r[k] for k in ("scope", "study", "tissue", "method", "panel"))
        groups[key][r["donor"]].append(r)
    if not groups:
        raise ValueError("no libraries")
    ans = []
    for k, ds in sorted(groups.items()):
        rec = dict(zip(("scope", "study", "tissue", "method", "panel"), k, strict=True))
        rec.update(donors=len(ds), libraries=sum(map(len, ds.values())))
        for metric in ("rho", "partial", "mae"):
            a = [_mean([r[metric] for r in z]) for z in ds.values()]
            rec[metric] = _mean(a)
            rec[metric + "_donors"] = int(np.isfinite(a).sum())
            rec[metric + "_libraries"] = sum(
                r[metric] != "" and np.isfinite(float(r[metric])) for z in ds.values() for r in z
            )
        ans.append(rec)
    return ans


def decompose(rows):
    """Split study minus tissue kNN score on common libraries.

    Positive contributions mean lower recovery after withdrawal for correlations.
    Missing corners cause rejection. Any undefined library score propagates.
    """
    groups = defaultdict(dict)
    ids = defaultdict(set)
    rows = list(rows)
    for r in rows:
        if r["method"] == "knn":
            ids[r["study"], r["tissue"], r["panel"], r["scope"]].add((r["library"], r["donor"]))
    for r in aggregate_libraries(rows):
        if r["method"] == "knn":
            groups[r["study"], r["tissue"], r["panel"]][r["scope"]] = r
    ans = []
    for (study, tissue, panel), g in sorted(groups.items()):
        if set(g) != set(CORNERS):
            raise ValueError("need both strict and both mixed kNN scopes")
        if any(ids[study, tissue, panel, k] != ids[study, tissue, panel, "study"] for k in g):
            raise ValueError("unmatched libraries")
        for metric in ("rho", "partial", "mae"):
            a, b, c, d = [g[s][metric] for s in CORNERS]
            valid = all(r[metric + "_libraries"] == r["libraries"] for r in g.values())
            fit, ref = (
                -factorial_effects({(0, 0): a, (0, 1): b, (1, 0): c, (1, 1): d})
                if valid
                else (np.nan, np.nan)
            )
            ans.append(
                {
                    "study": study,
                    "tissue": tissue,
                    "panel": panel,
                    "metric": metric,
                    "study_score": a,
                    "remove_ref": b,
                    "remove_fit": c,
                    "tissue_score": d,
                    "change": a - d if valid else np.nan,
                    "fit": fit,
                    "reference": ref,
                }
            )
    return ans
