"""Replay the complete two-group biopsy analysis on precomputed contrasts."""

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

if __package__:
    from ._tables import column, demo_pairs, execute, group, parser, read, require
else:
    from _tables import column, demo_pairs, execute, group, parser, read, require


OPTIONS = {"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9}
# Fixed seed of the original stratified resampling calculation.
SEED = 31519206


def programme(B, low, high, q, weights):
    """Drop unused vertices, anchor one score and add one slack per edge."""
    m = len(q)
    C = B[:, np.any(B != 0, axis=0)][:, 1:]
    Z = np.zeros((m, m))
    I = np.eye(m)
    A = csr_matrix(np.block([[C, Z], [-C, Z], [C, -I], [-C, -I]]))
    rhs = np.r_[high, -low, q, -q]
    cost = np.r_[np.zeros(C.shape[1]), weights]
    return C, A, rhs, cost


def optimise(cost, A, rhs):
    result = linprog(cost, A_ub=A, b_ub=rhs, bounds=(None, None), method="highs",
                     options=OPTIONS)
    require(result.success, result.message)
    return result


def check_solution(fit, A, rhs, cost):
    dual = fit.ineqlin.marginals
    proof = dict(
        primal=fit.fun, dual=rhs @ dual, duality_gap=abs(fit.fun - rhs @ dual),
        primal_violation=max(0, max(A @ fit.x - rhs)),
        dual_violation=max(max(abs(A.T @ dual - cost)), max(dual)),
        complementarity=max(abs(dual * fit.slack)),
    )
    require(max(list(proof.values())[2:]) < 1e-7, "LP certificate failed")
    return proof


def optimal_ranges(B, low, high, q, total, rows, d, p):
    """Min/max each edge among all near-optimal solutions."""
    m = len(rows)
    C, A, rhs, cost = programme(B, low, high, q, np.ones(m))
    from scipy.sparse import vstack
    A = vstack([A, csr_matrix(cost)], format="csr")
    rhs = np.r_[rhs, total + 1e-10]
    output = []
    for k, row in enumerate(rows):
        objective = np.r_[C[k], np.zeros(m)]
        a = optimise(objective, A, rhs).fun
        b = -optimise(-objective, A, rhs).fun
        require(b - a >= -1e-7, "Inconsistent optimal range")
        error = abs(d[k] - p[k])
        closest = abs(d[k] - np.clip(d[k], a, b))
        worst = max(abs(d[k] - a), abs(d[k] - b))
        output.append(dict(
            left=row["left"], right=row["right"], min_x=a, max_x=b, width=max(0, b - a),
            necessary_harm=int(closest > error + 1e-7), necessary_gain=int(worst < error - 1e-7),
        ))
    return output


def run(args):
    draws = args.draws if args.draws is not None else (32 if args.demo else 4000)
    require(draws > 0, "--draws must be positive")
    if args.demo:
        require(not args.check_intervals, "--check-intervals requires local data")
        rows = demo_pairs()
    else:
        records = read(args.input, "pairs",
                       "study test axis method scope left right raw d step policy constant e1 e2 e3")
        rows = [r for r in records if r["scope"] == "tissue"
                and (r["study"], r["test"], r["method"]) == (args.study, args.test, args.method)
                and (args.axis is None or r["axis"] == args.axis)]
    require(rows, "No matching tissue comparison; check --study, --test, --method and --axis")
    require(len({group(r) for r in rows}) == 1, "Multiple groups selected; specify --axis")
    pos = sorted({r["left"] for r in rows})
    neg = sorted({r["right"] for r in rows})
    nodes = neg + pos
    require(len(set(nodes)) == len(nodes) and all(x.strip() for x in nodes),
            "The two specimen sets must be distinct and nonempty")
    require(min(len(pos), len(neg)) >= 2, "Deletion requires at least two specimens per group")
    i = np.asarray([nodes.index(r["left"]) for r in rows])
    j = np.asarray([nodes.index(r["right"]) for r in rows])
    m = len(rows)
    require(len(set(zip(i, j))) == m == len(neg) * len(pos), "Expected a complete bipartite graph")
    B = np.eye(len(nodes))[i] - np.eye(len(nodes))[j]
    p, d, step, policy, fixed = (column(rows, k) for k in ("raw", "d", "step", "policy", "constant"))
    proxies = np.column_stack([column(rows, key) for key in ("e1", "e2", "e3")])
    require(np.allclose(step, np.median(proxies, axis=1)), "step must equal the median proposal")

    def rms(x):
        residual = x - B @ np.linalg.lstsq(B, x, rcond=None)[0]
        return np.mean(residual**2)**0.5

    require(max(rms(p), rms(d), *(rms(u) for u in proxies.T)) < 1e-10,
            "Initial, observed and individual proxy contrasts must each be score differences")

    def segment(u):
        low, high = np.minimum(p, p + u), np.maximum(p, p + u)
        return low, high, np.clip(d, low, high)

    tables = {}

    def evaluate(w, u=step, keep=False, certificate=False):
        used = w > 0
        mask = np.ones(m, bool) if keep else used
        denominator = w @ abs(d)
        require(denominator > 0, "Relative error undefined for zero measured magnitude")
        low, high, q = segment(u)
        C, A, rhs, cost = programme(B[mask], low[mask], high[mask], q[mask], w[mask])
        fit = optimise(cost, A, rhs)
        proof = check_solution(fit, A, rhs, cost)
        x = C @ fit.x[:C.shape[1]]
        if certificate:
            dual = fit.ineqlin.marginals
            tables["lp_certificate"] = [proof]
            tables["lp_multipliers"] = [
                dict(left=r["left"], right=r["right"], donor_optimum=x[k], lower=low[k],
                     upper=high[k], q=q[k], y_upper=dual[k], y_lower=dual[m + k],
                     y_positive_deviation=dual[2*m + k], y_negative_deviation=dual[3*m + k])
                for k, r in enumerate(rows)
            ]
        base = 1 - (w @ abs(d - p)) / denominator
        pair = w @ (abs(d - p) - abs(d - q)) / denominator
        gap = fit.fun / denominator
        coherent = pair - gap
        require(-1e-8 < coherent <= pair + 1e-8, "Inconsistent attainable gains")
        require(abs(w[mask] @ abs(d[mask] - x) / denominator - (1 - base - coherent)) < 1e-7,
                "Direct loss and projected loss disagree")
        count = len(np.unique(np.r_[i[used], j[used]]))
        return dict(data_nodes=count, edges=int(sum(used)), D=denominator, base=base,
                    pair_gain=pair, coherent_gain=coherent, cost=gap,
                    ratio=coherent / pair if pair > 1e-12 else np.nan,
                    unique_constraints=int(sum(used) - count + 1))

    weights = np.ones(m)
    core = evaluate(weights, certificate=True)
    proposals = [("Median", step), ("Proxy 1", proxies[:, 0]), ("Proxy 2", proxies[:, 1]),
                 ("Proxy 3", proxies[:, 2]), ("Mean", proxies.mean(1))]
    tables["proposal_geometry"] = [
        dict(proposal=key, rmse_initial=rms(p), rmse_measured=rms(d),
             rmse_endpoint=rms(p + u), rmse_projection=rms(segment(u)[2]),
             **evaluate(weights, u)) for key, u in proposals
    ]
    tables["optimal_face"] = optimal_ranges(
        B, *segment(step), core["cost"] * sum(abs(d)), rows, d, p
    )

    def compare(w):
        result = evaluate(w)
        retained = evaluate(w, keep=True)
        den = w @ abs(d)
        return dict(**result, retained_graph_gain=retained["coherent_gain"],
                    retained_graph_ratio=retained["ratio"],
                    selective=w @ (abs(p - d) - abs(policy - d)) / den,
                    vs_fixed=w @ (abs(fixed - d) - abs(policy - d)) / den)

    tables["donor_deletion"] = [
        dict(donor=node, group="positive" if k >= len(neg) else "negative",
             **compare(1.0 - abs(B[:, k]))) for k, node in enumerate(nodes)
    ]
    rng = np.random.default_rng(args.seed)
    W = np.column_stack([
        rng.multinomial(n, np.ones(n)/n, size=draws) for n in (len(neg), len(pos))
    ])
    mult = W[:, i] * W[:, j]
    if args.check_intervals:
        intervals = read(args.input, "intervals", "study test method axis scope against lo hi")
        den = mult @ abs(d)
        require(np.all(den > 0), "A bootstrap sample has zero measured magnitude")
        for key, vector in (("raw", p), ("constant", fixed)):
            values = mult @ (abs(d - vector) - abs(d - policy)) / den
            target = [r for r in intervals if r["scope"] == "tissue"
                      and group(r) == group(rows[0]) and r["against"] == key]
            require(len(target) == 1, f"Missing or duplicate intervals for {key}")
            expected = np.array([float(target[0][x]) for x in ("lo", "hi")])
            require(np.max(abs(np.quantile(values, [.025, .975]) - expected)) < 1e-9,
                    f"{key} intervals differ; check seed, number of draws and specimen order")
    tables["graph_resampling"] = [
        dict(draw=index, **compare(w.astype(float))) for index, w in enumerate(mult)
    ]
    summary = []
    for mode, key in (("omission", "donor_deletion"), ("resampling", "graph_resampling")):
        for metric in ("data_nodes", "edges", "unique_constraints", "base", "pair_gain",
                       "coherent_gain", "cost", "ratio", "retained_graph_gain",
                       "retained_graph_ratio", "selective", "vs_fixed"):
            values = np.asarray([r[metric] for r in tables[key]])
            values = values[np.isfinite(values)]
            summary_values = (np.quantile(values, [0, .025, .5, .975, 1])
                              if len(values) else np.full(5, np.nan))
            summary.append(dict(procedure=mode, metric=metric, finite=len(values),
                                **dict(zip(("minimum", "p025", "median", "p975", "maximum"),
                                           summary_values))))
    tables["graph_summary"] = summary
    return tables


if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--study", default="HCA11257986")
    cli.add_argument("--test", default="t_infiltration")
    cli.add_argument("--method", default="scVI")
    cli.add_argument("--axis", help="Required if the selected setting contains more than one axis")
    cli.add_argument("--draws", type=int, help="Bootstrap draws (demo: 32; local data: 4000)")
    cli.add_argument("--seed", type=int, default=SEED)
    cli.add_argument("--check-intervals", action="store_true",
                     help="Check bootstrap percentiles against an existing intervals.tsv")
    execute(cli, run)
