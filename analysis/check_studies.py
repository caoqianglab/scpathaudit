"""Cross-check precomputed specimen-graph bounds across tissue-held-out tasks."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linprog

if __package__:
    from ._tables import column, demo_pairs, execute, group, incidence, parser, read, require
else:
    from _tables import column, demo_pairs, execute, group, incidence, parser, read, require


def inputs(args):
    if args.demo:
        info = dict(study="synthetic", test="example", method="model", axis="score", scope="tissue")
        scores = dict(**info, pairs=6, patients=5, room=5/16, raw=10/16)
        limits = dict(**info, coherent=14/16, cycle_rank=2)
        return demo_pairs(), [scores], [limits]
    key = "study test axis method scope "
    return (
        read(args.input, "pairs", key + "left right raw d step e1 e2 e3"),
        read(args.input, "scores", key + "pairs patients room raw"),
        read(args.input, "limits", key + "coherent cycle_rank"),
    )


def check(row, limit, pairs):
    m = len(pairs)
    require(m == int(row["pairs"]), "Pair count mismatch")
    edges = [(r["left"], r["right"]) for r in pairs]
    require(all(node.strip() for edge in edges for node in edge), "Missing specimen")
    B = incidence(edges)
    n = B.shape[1]
    rank = int(np.linalg.matrix_rank(B))
    p, d, u = (column(pairs, field) for field in ("raw", "d", "step"))
    proxies = [column(pairs, field) for field in ("e1", "e2", "e3")]
    require(np.allclose(u, np.median(proxies, axis=0)), "Incorrect median proposal")

    def residual(w):
        return np.max(np.abs(w - B @ np.linalg.lstsq(B, w, rcond=None)[0]))

    require(max(residual(p), residual(d)) < 1e-8, "Incompatible initial or measured contrasts")
    denominator = sum(abs(d))
    require(denominator > 0, "Zero measured magnitude")
    low, high = np.minimum(p, p + u), np.maximum(p, p + u)
    q = np.clip(d, low, high)
    gain = (sum(abs(p - d)) - sum(abs(q - d))) / denominator
    require(abs(gain - float(row["room"])) < 1e-8, "Pairwise gain differs from scores.tsv")
    require(abs(1 - sum(abs(p - d)) / denominator - float(row["raw"])) < 1e-8,
            "Initial skill differs from scores.tsv")

    # Compare two equivalent LPs, with and without subtracting the clipped loss.
    C = B[:, 1:]
    I = np.eye(m)
    Z = np.zeros_like(I)
    A = np.block([[C, Z], [-C, Z], [C, -I], [-C, -I]])

    def loss(target):
        fit = linprog(
            np.r_[np.zeros(n - 1), np.ones(m)], A_ub=A,
            b_ub=np.r_[high, -low, target, -target], bounds=(None, None), method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        require(fit.success, fit.message)
        return fit.fun

    cost = loss(q) / denominator
    direct = (loss(d) - sum(abs(q - d))) / denominator
    require(abs(cost - direct) < 1e-7 and -1e-9 <= cost < gain + 1e-7,
            "Independent formulations of the consistency cost disagree")
    if abs(cost) < 1e-10:
        cost = 0.0
    require(m != rank or cost == 0, "A forest should have zero consistency cost")
    require(abs(float(limit["coherent"]) - float(row["raw"]) - gain + cost) < 1e-7,
            "Consistent optimum differs from limits.tsv")
    require(m - rank == int(limit["cycle_rank"]), "Cycle rank differs from limits.tsv")
    return dict(study=row["study"], test=row["test"], method=row["method"], axis=row["axis"],
                donors=row["patients"], nodes=n, edges=m, cycle_rank=m-rank, resid_q=residual(q),
                initial=row["raw"], pair_gain=gain, cost=cost, donor_gain=gain-cost,
                retained=(gain-cost)/gain if gain > 1e-9 else "", LP_difference=abs(direct-cost))


def run(args):
    pairs, scores, limits = inputs(args)
    grouped = defaultdict(list)
    for row in pairs:
        if row["scope"] == "tissue":
            grouped[group(row)].append(row)
    archived = {}
    for row in limits:
        if row["scope"] == "tissue":
            require(group(row) not in archived, "Duplicate limit")
            archived[group(row)] = row
    seen = set()
    output = []
    for row in scores:
        if row["scope"] != "tissue":
            continue
        key = group(row)
        require(key not in seen, "Duplicate score")
        seen.add(key)
        require(key in archived and key in grouped, f"Unmatched score {key}")
        output.append(check(row, archived[key], grouped[key]))
    require(output and seen == set(grouped) == set(archived), "Mismatched tissue groups")
    return {"study_graphs": output}


if __name__ == "__main__":
    execute(parser(__doc__), run)
