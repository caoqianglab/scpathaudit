"""Independent numerical, holdout and failure-mode checks for shift calibration."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from scpathaudit import Cohort, fit_shadow, prepare, shift


def with_singleton():
    # A/B and C/D are replicated tissues. E is a singleton tissue.
    angle = np.deg2rad([0, 4, 12, 81, 82, 85, 93, -60])
    profiles = np.column_stack((np.cos(angle), np.sin(angle)))
    return profiles, np.array(list("AABCCCDE")), np.array(list("aaabbbbc"))


def test_nearest_log_cosine_reference_and_query_independence():
    refs = np.array([[2, 0, 0], [0, 0, 5]])
    x = np.array([[1, 0, 0], [0, 3, 4], [0, -3, 0], [-1, 0, -1]])
    expected = np.log([1e-9, 0.2, 1.0, 1 + 1 / np.sqrt(2)])
    assert_allclose(shift.log_distance(x, refs), expected)
    assert_allclose(shift.log_distance(6 * x, refs[::-1]), expected)
    assert_allclose(shift.log_distance(x[1:2], refs), expected[1:2])
    # A query does not join the reference, even if repeated.
    assert_allclose(shift.log_distance(x[[1, 1]], refs), expected[[1, 1]])


def test_simulated_omissions_keep_only_eligible_library_rows(monkeypatch):
    x, s, t = with_singleton()
    calls = []
    distance = shift.log_distance

    def spy(query, reference):
        calls.append((query.copy(), reference.copy()))
        return distance(query, reference)

    monkeypatch.setattr(shift, "log_distance", spy)
    shift.fit_gate(x, s, t)
    # Explicit row oracles. Singleton participates as reference but never as query.
    expected = [
        ([0, 1], [2, 3, 4, 5, 6, 7]),
        ([0, 1], [3, 4, 5, 6, 7]),
        ([2], [0, 1, 3, 4, 5, 6, 7]),
        ([2], [3, 4, 5, 6, 7]),
        ([3, 4, 5], [0, 1, 2, 6, 7]),
        ([3, 4, 5], [0, 1, 2, 7]),
        ([6], [0, 1, 2, 3, 4, 5, 7]),
        ([6], [0, 1, 2, 7]),
    ]
    assert len(calls) == len(expected)
    for (q, r), (qi, ri) in zip(calls, expected, strict=True):
        assert_array_equal(q, x[qi])
        assert_array_equal(r, x[ri])


def test_gate_matches_study_balanced_weighted_logistic_score_equations():
    x, s, t = with_singleton()
    gate = shift.fit_gate(x, s, t)
    rows = []
    for key in "ABCD":
        indices = np.flatnonzero(s == key)
        for i in indices:
            for state in (0, 1):
                keep = (s != key) if not state else (t != t[i])
                # Unit profiles: cosine distance is half squared Euclidean distance.
                d = np.min(np.sum((x[keep] - x[i]) ** 2, axis=1)) / 2
                rows.append([np.log(d), state, 1.0 / (8 * len(indices))])
    log_d, labels, w = np.array(rows).T
    mean = np.average(log_d, weights=w)
    sd = np.sqrt(np.average((log_d - mean) ** 2, weights=w))
    assert_allclose((gate.center, gate.scale), (mean, sd), atol=1e-12)
    assert gate.slope > 0
    z = (log_d - mean) / sd
    pred = 1 / (1 + np.exp(-gate.intercept - gate.slope * z))
    err = (pred - labels) * w
    assert_allclose([sum(err), err @ z + 0.1 * gate.slope], [0, 0], atol=2e-5)
    # Duplicating all libraries in a single study does not increase its influence.
    idx = np.r_[np.arange(len(x)), [3, 4, 5], [3, 4, 5]][::-1]
    other = shift.fit_gate(x[idx], s[idx], t[idx])
    assert_allclose(other.score(x, x[3:]), gate.score(x, x[3:]), atol=1e-10)


def test_gate_is_a_distance_score_not_a_diagnosis():
    gate = shift.fit_gate(*with_singleton())
    query = [[1.0, 0]]
    near, far = [[2, 0]], [[0, 1]]
    # An absent tissue can contain a profile identical to an unrelated reference.
    # A represented tissue can have no close reference library at all.
    absent = gate.score(query, near)
    present = gate.score(query, far)
    assert absent < present
    # Merely deleting the closest library can also inflate the score.
    assert_allclose(gate.score(query, near + far), absent)
    assert_allclose(
        gate.score(query, far),
        1 / (1 + np.exp(-gate.intercept + gate.slope * gate.center / gate.scale)),
    )


def test_identical_profiles_are_uninformative():
    g = shift.fit_gate(np.ones((4, 2)), list("ABCD"), list("aabb"))
    assert g.scale == 1e-6
    assert g.slope == 0
    assert_allclose(g.score([[1, 0], [0, 1]], [[1, 0]]), 0.5)


def test_optimizer_failure_raises(monkeypatch):
    monkeypatch.setattr(shift, "minimize", lambda *a, **k: SimpleNamespace(success=False))
    with pytest.raises(RuntimeError):
        shift.fit_gate(*with_singleton())


@pytest.mark.parametrize(
    "args", [(0, 0, 0, 1), (0, -1, 0, 1), (0, 1, 0, -1), (np.nan, 1, 2, 3), (0, 1, np.inf, 3)]
)
def test_bad_gate_parameters(args):
    with pytest.raises(ValueError):
        shift.ShiftGate(*args)


@pytest.mark.parametrize("x", [[], [1, 2], [[]], [[0, 0]], [[np.nan, 2]], [[1, np.inf]], [[3]]])
def test_bad_profile(x):
    with pytest.raises(ValueError):
        shift.log_distance(x, [[1, 0]])
    with pytest.raises(ValueError):
        shift.log_distance([[1, 0]], x)


@pytest.mark.parametrize(
    "study,tissue",
    [
        (list("ABC"), list("aaa")),
        (list("ABC"), list("abc")),
        (list("AAB"), list("abb")),
        (list("AB"), list("aab")),
        (list("ABC"), list("ab")),
        (["A", "", "C"], list("aab")),
        (list("ABC"), ["a", "a", None]),
    ],
)
def test_invalid_gate_layout(study, tissue):
    with pytest.raises(ValueError):
        shift.fit_gate(np.eye(3), study, tissue)


def test_residual_feature_order_and_proxy_permutation():
    base = np.array([4, 5, 6, 7])
    proposals = np.array([[3, 1, 5], [-7, -1, -3], [-5, 2, 4], [5, 0, 5]])
    expected = [[4, 3, 1], [5, -3, -1], [6, 2, 0], [7, 5, 0]]
    for order in permutations(range(3)):
        assert_array_equal(shift.proposal_features(base, proposals[:, order]), expected)


def blocks():
    rng = np.random.default_rng(270)
    out = []
    for state in (0, 1):
        for key, n in (("A", 3), ("B", 19)):
            base = rng.normal(size=(n, 3))
            proposals = rng.normal(size=(n, 3, 3)) + 0.3
            observed = 0.7 * base + (2 * state - 1) * proposals.mean(axis=-1)
            observed[:, 2] = 0.0
            out.append((state, key, observed, base, proposals))
    return out


def independent_ridge(simulations, penalty, n_features=3):
    # Direct RMS-scaled weighted least squares with three pseudo-observations
    # for the penalty. No normal equations or production feature helper.
    design, response = [], []
    for _, _, observed, base, proxies in simulations:
        scales = np.linalg.norm(observed, axis=0) / np.sqrt(len(observed))
        axes = np.flatnonzero(scales > 1e-10)
        weight = 1 / np.sqrt(len(simulations) * len(axes) * len(base))
        for j in axes:
            for i in range(len(base)):
                low, med, high = sorted(proxies[i, j])
                consensus = low if low > 0 else high if high < 0 else 0.0
                a = weight / scales[j]
                design.append(a * np.array([base[i, j], med, consensus]))
                response.append(a * (observed[i, j] - base[i, j]))
    x = np.vstack([np.asarray(design)[:, :n_features], np.sqrt(penalty) * np.eye(n_features)])
    y = np.r_[response, np.zeros(n_features)]
    return np.linalg.lstsq(x, y, rcond=None)[0]


@pytest.mark.parametrize("penalty", [0.1, 0.035, 2.0])
def test_fitted_regimes_pooled_and_scalar_match_direct_ridge(penalty):
    b = blocks()
    fit = shift.fit_calibration(iter(b), penalty=penalty)
    assert_allclose(fit.supported, independent_ridge(b[:2], penalty), atol=1e-12)
    assert_allclose(fit.missing, independent_ridge(b[2:], penalty), atol=1e-12)
    assert_allclose(fit.pooled, independent_ridge(b, penalty), atol=1e-12)
    assert_allclose(fit.scalar, 1 + independent_ridge(b, penalty, 1)[0], atol=1e-12)
    assert not np.allclose(fit.pooled, np.mean([fit.supported, fit.missing], axis=0))


def test_rms_invariance_study_weight_and_inert_degenerate_axis():
    b = blocks()
    first = shift.fit_calibration(b)
    altered = []
    for state, key, d, p, e in reversed(b):
        units = np.array([1e-4, 9e5, 1.0]) if key == "A" else np.array([31, 2, 1])
        d, p, e = d * units, p * units, e * units[:, None]
        d[:, 2] = 1e-12
        p[:, 2] = e[:, 2, :].max() + 1e5
        copies = 70 if key == "A" else 1
        altered.append((state, key, *(np.repeat(a, copies, axis=0) for a in (d, p, e))))
    second = shift.fit_calibration(altered)
    for name in ("supported", "missing", "pooled", "scalar"):
        assert_allclose(getattr(first, name), getattr(second, name), atol=3e-13)


def test_held_out_outcome_is_not_used_in_predict_or_fit_state():
    # Outer split is the caller's responsibility. Only training blocks reach fit.
    training = blocks()
    x, study, tissue = with_singleton()
    rng = np.random.default_rng(831)
    held_out = rng.normal(size=(5, 2 + 3 + 3 + 9))
    # Layout: non-target profile, observed endpoint, original, three proxies per axis.
    profile, observed, base, proxy_columns = np.split(held_out, [2, 5, 8], axis=1)
    proxies = proxy_columns.reshape(5, 3, 3)
    gate = shift.fit_gate(x, study, tissue)
    fit = shift.fit_calibration(training)
    score = gate.score(profile, x)[:, None]
    before = fit.predict(base, proxies, score)
    observed[:] = np.nan
    score_again = gate.score(profile, x)[:, None]
    assert_array_equal(score_again, score)
    assert_array_equal(fit.predict(base, proxies, score_again), before)
    for _, _, d, p, e in training:
        d[:] = p[:] = e[:] = np.nan
    assert_array_equal(fit.predict(base, proxies, score), before)
    # No transductive normalization over query outcomes or neighboring rows.
    for i in range(len(base)):
        assert_allclose(fit.predict(base[i], proxies[i], score[i, 0]), before[i])


def test_mixture_before_clipping_pooled_and_counterexample():
    fit = shift.ShiftCalibration((2, 0, 0), (-1, 0, 0), (0, 0, 0.25), 1)
    p = np.full((5, 2), 4.0)
    e = np.broadcast_to([1.0, 2.0, 3.0], (5, 2, 3))
    g = np.array([0, 0.25, 0.5, 0.75, 1.0])[:, None]
    expected = np.repeat([[6.0], [6.0], [6.0], [3.0], [2.0]], 2, axis=1)
    assert_array_equal(fit.predict(p, e, g), expected)
    assert_array_equal(fit.predict(p, e, g, pooled=True), np.full_like(p, 4.25))
    # A perfect original prediction can be worsened without reversing its sign.
    assert abs(fit.predict(4, [1, 2, 3], 0) - 4) == 2


@pytest.mark.parametrize("budget", [0, 0.03, 0.5, np.nextafter(1.0, 0.0)])
def test_strict_sign_cap_zero_anchor_and_swap_symmetry(budget):
    fit = shift.ShiftCalibration((-8, 3, 0), (10, -1, 2), (-5, 0, 0), 1)
    p = np.array([-8.0, 0.0, 2.0, np.nextafter(0.0, 1.0), -np.finfo(float).tiny])
    e = np.ones((len(p), 3))
    for g in [0, 0.5, 1, np.linspace(0, 1, len(p))]:
        x = fit.predict(p, e, g, budget=budget)
        assert_array_equal(np.sign(x), np.sign(p))
        assert_array_equal(fit.predict(-p, -e, g, budget=budget), -x)
        assert np.all(abs(x - p) <= budget * abs(p) + np.spacing(abs(p)))
        if budget == 0:
            assert_array_equal(x, p)


@pytest.mark.parametrize(
    "base,proposals",
    [
        ([], np.empty((0, 3))),
        (np.inf, [1, 2, 3]),
        (2, [0, np.nan, 2]),
        ([1], [1, 2, 3]),
        (2, [1, 2]),
        (2, [1, 2, 3, 4]),
        ([[1]], [[1, 2, 3]]),
    ],
)
def test_invalid_proposals(base, proposals):
    with pytest.raises(ValueError):
        shift.proposal_features(base, proposals)


@pytest.mark.parametrize(
    "score,budget",
    [
        (-0.01, 0.5),
        (1.1, 0.5),
        (np.nan, 0.5),
        (np.inf, 0.5),
        ([0, 0.1], 0.5),
        (0, -0.1),
        (0, 1),
        (0, np.nan),
        (0, np.inf),
        (0, [0.5]),
    ],
)
def test_invalid_prediction_arguments(score, budget):
    c = shift.ShiftCalibration((1, 2, 3), (1, 2, 3), (1, 2, 3), 1.0)
    with pytest.raises(ValueError):
        c.predict(1, [1, 2, 3], score, budget=budget)


@pytest.mark.parametrize(
    "coef,scalar", [([1, 2], 1), ([1, 2, np.inf], 1), ([1, 2, 3], np.nan), ([1, 2, 3], [1])]
)
def test_invalid_coefficients(coef, scalar):
    with pytest.raises(ValueError):
        shift.ShiftCalibration((1, 2, 3), (1, 2, 3), coef, scalar)


@pytest.mark.parametrize("penalty", [0, -1, np.inf, np.nan, [0.1]])
def test_invalid_penalty(penalty):
    with pytest.raises(ValueError):
        shift.fit_calibration(blocks(), penalty=penalty)


def test_invalid_simulations():
    b = blocks()
    _, k, d, p, e = b[0]
    bad = [
        (2, k, d, p, e),
        (0, k, d[:, 0], p, e),
        (0, k, d[:1], p, e),
        (0, k, d * 0, p, e),
        (0, k, d * np.nan, p, e),
        (0, k, d, p, e[:, :, :2]),
    ]
    for candidate in [[], b[:2], b[:-1], b + [b[0]], *[[x, *b[1:]] for x in bad]]:
        with pytest.raises(ValueError):
            shift.fit_calibration(candidate)


def test_supported_and_missing_training_data_are_separate():
    b = blocks()
    original = shift.fit_calibration(b)
    for state, _key, d, _p, _e in b:
        if state == 1:
            d *= -1
    after = shift.fit_calibration(b)
    assert_array_equal(original.supported, after.supported)
    for name in ("missing", "pooled", "scalar"):
        assert not np.allclose(getattr(original, name), getattr(after, name))
    _, _, _, base, proxies = b[0]
    assert_array_equal(original.predict(base, proxies, 0), after.predict(base, proxies, 0))


def test_doubling_all_axes_or_reversing_a_pair_leaves_fit_unchanged():
    b = blocks()
    first = shift.fit_calibration(b)
    transformed = []
    for state, key, d, p, e in b:
        sign = np.where(np.arange(len(d)) % 2 == 0, -1, 1)[:, None]
        transformed.append(
            (
                state,
                key,
                *(np.repeat(a, 2, axis=1) for a in (d * sign, p * sign, e * sign[..., None])),
            )
        )
    second = shift.fit_calibration(transformed)
    for name in ("supported", "missing", "pooled", "scalar"):
        assert_allclose(getattr(first, name), getattr(second, name), atol=1e-13)


def test_training_signal_can_contradict_direction_even_when_proxy_agrees():
    # Even unanimous proxies cannot create an effect from zero or flip an
    # incorrect sign if all training outcomes are the negative of base.
    p = np.array([[1.0], [-2.0], [0.0]])
    residuals = np.repeat((-2 * p)[..., None], 3, axis=-1)
    fit = shift.fit_calibration([(state, "A", -p, p, residuals) for state in (0, 1)])
    assert fit.scalar < 0
    assert_allclose(fit.predict(p, residuals, 0.5), p / 2)
    assert_allclose(fit.predict(p, residuals, 0.5, pooled=True), p / 2)


def test_query_target_and_annotation_perturbation_cannot_change_masked_correction():
    # Synthetic library means with a strictly external fifth study.
    rng = np.random.default_rng(319)
    ids = np.array([f"L{i}" for i in range(20)])
    study = np.repeat(list("ABCDE"), 4)
    tissue = np.repeat(list("aabbc"), 4)
    genes = np.array([f"g{i}" for i in range(24)])
    targets = {"g0": 1, "g1": 1, "g2": -1, "g3": -1}
    counts = rng.poisson(3, size=(20, len(genes)))
    training = study != "E"
    query = ~training

    def analyze(matrix, labels):
        obs = {"cell": ids, "library": ids, "donor": ids, "study": study, "tissue": labels}
        dataset = prepare(Cohort(matrix, genes, obs), {"panel": targets})
        x = dataset.x.toarray().astype(float)
        y = dataset.y
        gate = shift.fit_gate(x[training], study[training], labels[training])

        def predict(q, ref):
            assert not (q & ref).any() and not (query & ref).any()
            bridge = fit_shadow(
                x[ref],
                y[ref],
                dataset.genes,
                study[ref],
                embedding_genes=dataset.genes[:4],
                targets=targets,
            )
            # A minimal nearest-profile readout, always from eligible studies.
            cosine = x[q] @ x[ref].T / np.linalg.norm(x[ref], axis=1)
            nearest = np.flatnonzero(ref)[cosine.argmax(axis=1)]
            proxy = bridge.transform(x[q] - x[nearest], dataset.genes)
            return y[nearest], proxy

        def difference(rows):
            return rows[1:] - rows[:1]

        sims = []
        for key in np.unique(study[training]):
            test = study == key
            for state in (0, 1):
                ref = training & (~test if not state else labels != labels[test][0])
                p, e = predict(test, ref)
                sims.append((state, key, difference(y[test]), difference(p), difference(e)))
        fit = shift.fit_calibration(sims)
        p, e = predict(query, training)
        g = gate.score(x[query], x[training])[:, None]
        corrected = fit.predict(difference(p), difference(e), (g[1:] + g[:1]) / 2)
        return difference(y[query]), g, p, e, corrected

    original = analyze(counts, tissue)
    altered = counts.copy()
    altered[-1, 0] += 1000000
    labels = tissue.copy()
    labels[query] = "a"
    perturbed = analyze(altered, labels)
    assert not np.allclose(original[0], perturbed[0])
    for expected, obtained in zip(original[1:], perturbed[1:], strict=True):
        assert_array_equal(obtained, expected)
