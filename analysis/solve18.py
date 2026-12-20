"""Replay absolute and Euclidean bounds across two measurement halves and full data."""

from collections import defaultdict

import numpy as np
from scipy.linalg import orth
from scipy.optimize import linprog, minimize

if __package__:
    from ._tables import column, demo_pairs, execute, incidence, parser, read, require
else:
    from _tables import column, demo_pairs, execute, incidence, parser, read, require


OPTIONS = {"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9}
KEYS = ("raw1", "raw2", "rawBC", "rawSM", "pair1", "pair2", "pairBC", "pairSM",
        "graph1", "graph2", "viol", "gap")


def solve(d, raw, step, B):
    """Absolute-loss skill, movement bound, clipped bound and joint bound."""
    low, high = np.minimum(raw, raw + step), np.maximum(raw, raw + step)
    E = np.eye(len(d))
    Z = np.zeros_like(E)
    M = np.block([[B, Z], [-B, Z], [B, -E], [-B, -E]])
    res = linprog(
        np.r_[np.zeros(B.shape[1]), np.ones(len(d))], A_ub=M,
        b_ub=np.r_[high, -low, d, -d], bounds=(None, None), method="highs", options=OPTIONS,
    )
    require(res.success, res.message)
    initial = abs(d - raw).sum()
    pair = abs(d - np.clip(d, low, high)).sum()
    out = 1 - np.array([initial, max(0, initial - abs(step).sum()), pair, res.fun]) / abs(d).sum()
    require(np.all(np.diff(out[[0, 3, 2, 1]]) >= -1e-7), "Inconsistent absolute-loss bounds")
    return out


def props(d, p, step, B):
    low, high = np.minimum(p, p + step), np.maximum(p, p + step)
    q = np.clip(d, low, high)
    A = orth(B)
    U = np.r_[A, -A]
    v = np.r_[high, -low]
    require(np.max(abs(p - A @ (A.T @ p))) < 1e-8, "Initial prediction is not a score difference")
    norm = np.linalg.norm(d)
    require(norm > 0, "Relative metrics require nonzero measured magnitude")

    def metrics(x):
        e = abs(d - x)
        s = abs(x) + abs(d)
        return [sum(e) / sum(abs(d)), np.linalg.norm(e) / norm, sum(e) / sum(s),
                np.divide(2 * e, s, out=np.zeros_like(e), where=s > 0).mean()]

    # Project in an orthonormal basis. A separate LP checks the first-order gap.
    target = A.T @ d
    fit = minimize(
        lambda a: 0.5 * sum((a - target)**2), A.T @ p, jac=lambda a: a - target,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda a: v - U @ a, "jac": lambda a: -U},
        options={"ftol": 1e-13, "maxiter": 600},
    )
    x = fit.x
    gradient = x - target
    error = (U @ x - v).max()
    cert = linprog(gradient, A_ub=U, b_ub=v, bounds=(None, None), method="highs", options=OPTIONS)
    require(cert.success, cert.message)
    gap = 2 * (gradient @ x - cert.fun) / norm**2
    require(error < 1e-8 and abs(gap) < 1e-7,
            f"L2 certificate failed (violation={error}, gap={gap}): {fit.message}")
    g1 = 1 - solve(d, p, step, B)[3]
    g2 = metrics(A @ x)[1]
    raw, clipped = metrics(p), metrics(q)
    require(clipped[1] - 1e-7 <= g2 <= raw[1] + 1e-7, "Invalid Euclidean optimum")
    return dict(zip(KEYS, raw + clipped + [g1, g2, error, gap]))


def witness():
    """Check the same unordered triples on two layouts of a fixed 3-by-2 graph."""
    B = np.eye(5)[[0, 0, 1, 1, 2, 2]] - np.eye(5)[[3, 4, 3, 4, 3, 4]]
    d = np.array([2., 2., 2., 2., 4., 4.])
    p = d - 1
    layouts = {
        "row": [[1, 1, .5, .5, 1, 1]] * 3,
        "diagonal": [[1, 1.5, .5, 1, 1, 1.5], [1, .5, 1.5, 1, 1.5, 1], [.5] * 6],
    }
    output, triples = [], []
    for name, proxies in layouts.items():
        require(np.allclose(np.array(proxies) @ np.linalg.pinv(B.T) @ B.T, proxies),
                "Invalid input for the example")
        step = np.median(proxies, axis=0)
        triples.append(sorted(zip(d, p, step)))
        metrics = props(d, p, step, B)
        expected = [1/16, np.sqrt(.5/48)] if name == "row" else [2/16, np.sqrt(1/48)]
        require(np.allclose([metrics["graph1"], metrics["graph2"]], expected),
                f"Example failed: {name}")
        output.append(dict(layout=name, **metrics))
    require(triples[0] == triples[1], "Example triples differ")
    return output


def inputs(args):
    if not args.demo:
        return (read(args.input, "predictions", "study method i j raw step"),
                read(args.input, "halves", "study index split A B full"))
    predictions = []
    for k, row in enumerate(demo_pairs()):
        predictions.append(dict(study="synthetic", method="model", i=k//2, j=3+k%2,
                                raw=row["raw"], step=row["step"]))
    halves = [dict(study="synthetic", index=k, split=0, A=d-.05, B=d+.05, full=d)
              for k, d in enumerate([2., 2., 4., 0., 0.])]
    return predictions, halves


def run(args):
    pairs, halves = inputs(args)
    maps = defaultdict(dict)
    observations = defaultdict(dict)
    for row in pairs:
        study, method = row["study"], row["method"]
        require(study.strip() and method.strip(), "Missing study or method")
        edge = int(row["i"]), int(row["j"])
        values = maps[study].setdefault(method, {})
        require(edge not in values, "Duplicate study-method edge")
        values[edge] = row
    for row in halves:
        idx, split = int(row["index"]), int(row["split"])
        sample = observations[row["study"]].setdefault(split, {})
        require(idx >= 0 and split >= 0 and idx not in sample, "Invalid or duplicate index")
        sample[idx] = row
    require(set(maps) == set(observations), "Study mismatch between predictions and halves")
    results = []
    for study, methods in maps.items():
        edges = list(next(iter(methods.values())))
        B = incidence(edges)
        splits = observations[study]
        require(0 in splits, "Split zero is required for the full measurement")
        nodes = sorted({s for edge in edges for s in edge})
        require(nodes[0] >= 0, "Invalid specimen index")
        i, j = np.array(edges).T
        predictions = {}
        for method, values in methods.items():
            require(set(values) == set(edges), "Candidate methods have different edge sets")
            rows = [values[e] for e in edges]
            predictions[method] = column(rows, "raw"), column(rows, "step")
        for split in sorted(splits):
            sample = splits[split]
            require(set(sample) == set(splits[0]) and sorted(sample) == list(range(len(sample)))
                    and nodes[-1] < len(sample), "Missing or misaligned specimen indices")
            vals = [sample[k] for k in sorted(sample)]
            for side in (["A", "B", "full"] if split == 0 else ["A", "B"]):
                scores = column(vals, side)
                d = scores[i] - scores[j]
                for method, (p, step) in predictions.items():
                    results.append(dict(study=study, split=split, side=side, candidate=method,
                                        **props(d, p, step, B)))
    return {"witness18": witness(), "fits": results}


if __name__ == "__main__":
    execute(parser(__doc__), run)
