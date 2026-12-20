"""Independent checks for the three-proxy adjustment and training-only readouts."""

import hashlib
from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from scpathaudit import Adjustment, ShadowBridge, adjust_contrast, fit_shadow


@pytest.mark.parametrize(
    "base,proposals,expected",
    [
        (10, [5, 1, 3], 1),  # nearest edge, not the median
        (-10, [-4, -2, -8], -2),
        (4, [-6, -7, -3], -2),  # capped even against the base
        (-4, [8, 9, 10], 2),
        (1, [3, 4, 5], 0.5),
        (2, [-1, 10, 10], 0),  # two votes do not suffice
        (5, [3, 0, 4], 0),
        (-5, [-9, -2, 0], 0),
        (0, [8, 8, 8], 0),  # no new contrast
        (0, [-1, -2, -3], 0),
    ],
)
def test_scalar_consensus(base, proposals, expected):
    result = adjust_contrast(base, proposals)
    assert isinstance(result, Adjustment)
    assert np.shape(result.corrected) == ()
    assert (result.low, result.high) == (min(proposals), max(proposals))
    assert result.step == expected
    assert result.corrected == base + expected


@pytest.mark.parametrize("budget", [0, 0.02, 0.5, np.nextafter(1.0, 0.0)])
def test_covered_residual_gain_bound_and_symmetry(budget):
    rng = np.random.default_rng(721)
    base = rng.uniform(-3, 3, (17, 11))
    base[:, 0] = 0
    p = rng.uniform(-4, 4, (*base.shape, 3))
    p[:4] = abs(p[:4])
    p[4:8] = -abs(p[4:8])
    p[8:10, :, 0] = 0
    original = (base.copy(), p.copy())
    a = adjust_contrast(base, p, budget=budget)
    for value in (a.step, a.low, a.high, a.corrected):
        assert value.shape == base.shape
    assert_array_equal(a.low, p.min(axis=-1))
    assert_array_equal(a.high, p.max(axis=-1))
    assert_array_equal(a.corrected, base + a.step)
    assert_array_equal(np.sign(a.corrected), np.sign(base))
    assert np.all(abs(a.step) <= budget * abs(base))
    agree = np.all(p > 0, axis=-1) | np.all(p < 0, axis=-1)
    assert_array_equal(a.step != 0, agree & (base != 0) & (budget > 0))

    # If the true residual belongs to the proposal range, the absolute gain
    # is exactly the accepted step magnitude, including the two endpoints.
    for fraction in (0, 1, rng.random(base.shape)):
        residual = a.low + fraction * (a.high - a.low)
        actual = base + residual
        gain = abs(actual - base) - abs(actual - a.corrected)
        assert_allclose(gain, abs(a.step), atol=3e-15)
    # Without coverage, the triangle inequality still bounds damage.
    actual = rng.normal(size=base.shape)
    damage = abs(actual - a.corrected) - abs(actual - base)
    assert np.all(abs(damage) <= abs(a.step) + 3e-15)
    for order in permutations(range(3)):
        r = adjust_contrast(-base, -p[..., order], budget=budget)
        assert_array_equal(r.low, -a.high)
        assert_array_equal(r.high, -a.low)
        assert_array_equal(r.step, -a.step)
        assert_array_equal(r.corrected, -a.corrected)
    assert_array_equal(base, original[0])
    assert_array_equal(p, original[1])


def test_uncovered_residual_can_increase_error_even_with_correct_direction():
    a = adjust_contrast(8, [4, 5, 6])
    actual = 9
    assert a.corrected == 12
    assert abs(actual - a.corrected) > abs(actual - 8)
    # When the unadjusted prediction is exact, the full damage bound is attained.
    assert abs(8 - a.corrected) == abs(a.step) == 4


@pytest.mark.parametrize(
    "base,proposals",
    [
        ([], np.empty((0, 3))),
        (1, [[1, 2, 3]]),
        ([1], [1, 2, 3]),
        ([1, 2], np.ones((3, 2))),
        (1, [1, 2]),
        (1, [1, 2, 3, 4]),
        ([1, 2], np.ones((1, 3))),
        (np.inf, [1, 2, 3]),
        (np.nan, [1, 2, 3]),
        (1, [2, np.nan, 4]),
        (1, [-np.inf, 2, 4]),
    ],
)
def test_bad_contrasts(base, proposals):
    with pytest.raises(ValueError):
        adjust_contrast(base, proposals)


@pytest.mark.parametrize("budget", [-0.1, 1, 2, np.inf, np.nan, np.array([0.5]), 0.3 + 0.1j])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        adjust_contrast(1, [1, 2, 3], budget=budget)


@pytest.fixture
def training():
    rng = np.random.default_rng(57)
    return {
        "x": rng.normal(size=(11, 12)),
        "y": rng.normal(size=(11, 2)),
        "genes": np.array([f"G{i}" for i in range(12)]),
        "study": np.array(list("ABACCABABAC")),
        "embedding_genes": ("G9", "G2", "G5"),
        "targets": ("targetA", "targetB"),
    }


def test_disjoint_hash_partition_primal_ridge_and_immutable_fit(training):
    x, y = training["x"].copy(), training["y"].copy()
    bridge = fit_shadow(**training)
    assert isinstance(bridge, ShadowBridge)
    assert_array_equal(training["x"], x)
    assert_array_equal(training["y"], y)
    genes = tuple(training["genes"])
    assert bridge.genes == genes
    order = sorted(
        set(genes) - set(training["embedding_genes"]),
        key=lambda g: hashlib.sha256(g.encode()).hexdigest(),
    )
    expected = {g: i % 3 for i, g in enumerate(order)}
    assert_array_equal(bridge.block, [expected.get(g, -1) for g in genes])
    assert_array_equal(bridge.weights[bridge.block == -1], 0)
    for arr in (bridge.block, bridge.weights):
        assert not arr.flags.writeable
    # Compare the dual implementation with a feature-space normal equation.
    s = training["study"]
    same = (s[:, None] == s[None, :]).astype(float)
    center = np.eye(len(s)) - same / same.sum(axis=1, keepdims=True)
    for block in range(3):
        mask = bridge.block == block
        z = center @ x[:, mask]
        penalty = 0.1 * np.sum(z**2) / len(z)
        expected_weights = np.linalg.solve(
            z.T @ z + penalty * np.eye(mask.sum()), z.T @ center @ y
        )
        assert_allclose(bridge.weights[mask], expected_weights, atol=1e-12)


def test_projection_sparse_dense_and_single_block_perturbation(training):
    b = fit_shadow(**training)
    x, genes = training["x"][:5].copy(), training["genes"]
    out = b.transform(x, genes)
    assert out.shape == (5, 2, 3)
    for k in range(3):
        assert_allclose(out[..., k], x @ (b.weights * (b.block == k)[:, None]), atol=1e-13)
    for fmt in (sparse.csr_matrix, sparse.csc_matrix, sparse.csr_array):
        assert_allclose(b.transform(fmt(x), genes), out, atol=1e-13)
    # Identity input isolates each gene and tests all off-block entries.
    individual = b.transform(sparse.eye(len(genes), format="csr"), genes)
    for k in range(3):
        assert_array_equal(individual[b.block != k, :, k], 0)
        assert_array_equal(individual[b.block == k, :, k], b.weights[b.block == k])
    x[:, b.block == -1] += 1e6
    assert_array_equal(b.transform(x, genes), out)


def test_study_offsets_embedding_mask_and_row_gene_equivariance(training):
    b = fit_shadow(**training)
    rng = np.random.default_rng(11)
    x, y, s = training["x"], training["y"], training["study"]
    _, group = np.unique(s, return_inverse=True)
    x2 = x + rng.normal(size=(3, x.shape[1]))[group]
    y2 = y + rng.normal(size=(3, y.shape[1]))[group]
    x2[:, b.block == -1] = rng.normal(size=(len(x), 3)) * 1e5
    rows, columns = rng.permutation(len(s)), rng.permutation(x.shape[1])
    changed = dict(
        training,
        x=x2[rows][:, columns],
        y=y2[rows],
        study=s[rows],
        genes=training["genes"][columns],
    )
    fit = fit_shadow(**changed)
    assert_array_equal(fit.block, b.block[columns])
    assert_allclose(fit.weights, b.weights[columns], atol=1e-12)
    assert_allclose(fit.transform(x[:, columns], fit.genes), b.transform(x, b.genes), atol=1e-12)
    with pytest.raises(ValueError):
        fit.transform(x, b.genes)


def test_no_variation_in_even_one_block_is_rejected(training):
    b = fit_shadow(**training)
    x = training["x"]
    offsets = np.unique(training["study"], return_inverse=True)[1]
    x[:, b.block == 1] = offsets[:, None]
    with pytest.raises(ValueError):
        fit_shadow(**training)


@pytest.mark.parametrize(
    "changes",
    [
        {"x": np.ones((11, 11))},
        {"x": np.ones(12)},
        {"y": np.ones(11)},
        {"y": np.empty((11, 0))},
        {"y": np.ones((12, 2))},
        {"study": ["s"] * 10},
        {"study": ["s"] * 10 + [""]},
        {"genes": ["G0"] * 12},
        {"genes": [" G0"] + [f"G{i}" for i in range(1, 12)]},
        {"targets": ["G0"]},
        {"targets": ["G2"]},
        {"embedding_genes": ["missing"]},
        {"embedding_genes": [f"G{i}" for i in range(10)]},
        {"penalty": 0},
        {"penalty": -1},
        {"penalty": np.inf},
        {"penalty": np.nan},
        {"penalty": np.array([0.2])},
        {"penalty": 0.2 + 0j},
    ],
)
def test_invalid_training_inputs(training, changes):
    with pytest.raises(ValueError):
        fit_shadow(**{**training, **changes})


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_fit_and_projection(training, bad):
    b = fit_shadow(**training)
    for field in ("x", "y"):
        invalid = training[field].copy()
        invalid[0, 0] = bad
        with pytest.raises(ValueError):
            fit_shadow(**{**training, field: invalid})
    x = training["x"].copy()
    x[0, 0] = bad
    for matrix in (x, sparse.csr_matrix(x)):
        with pytest.raises(ValueError):
            b.transform(matrix, b.genes)


def test_wrong_projection_width_and_order(training):
    b = fit_shadow(**training)
    x = training["x"]
    with pytest.raises(ValueError):
        b.transform(x[:, :-1], b.genes)
    with pytest.raises(ValueError):
        b.transform(x, b.genes[::-1])
    with pytest.raises(ValueError):
        b.transform(x[0], b.genes)
    with pytest.raises(ValueError):
        b.transform(np.ones((2, x.shape[1], 3)), b.genes)


@pytest.mark.parametrize("orientation", [-1, 1])
def test_sign_retained_at_smallest_subnormal_and_finite_overflow_rejected(orientation):
    smallest = orientation * np.nextafter(0.0, 1.0)
    result = adjust_contrast(smallest, [-orientation] * 3, budget=0.75)
    assert result.step == 0
    assert result.corrected == smallest
    biggest = orientation * np.finfo(float).max
    with pytest.raises(ValueError):
        adjust_contrast(biggest, [biggest] * 3)


@pytest.mark.parametrize("n_shadow", [3, 4, 8])
def test_minimal_and_uneven_blocks(training, n_shadow):
    training["embedding_genes"] = training["genes"][n_shadow:]
    b = fit_shadow(**training)
    sizes = np.bincount(b.block[b.block >= 0])
    assert_array_equal(sizes, np.bincount(np.arange(n_shadow) % 3))
    assert_array_equal(b.block[n_shadow:], -1)
    assert_array_equal(b.weights[n_shadow:], 0)


def test_between_study_outcome_differences_alone_cannot_create_readouts(training):
    labels = np.unique(training["study"], return_inverse=True)[1]
    training["y"] = np.column_stack((labels, 7 * labels + 4))
    fit = fit_shadow(**training)
    assert_array_equal(fit.weights, 0)
    assert_array_equal(fit.transform(training["x"], fit.genes), 0)


def test_pair_adjustment_need_not_be_differences_of_any_single_score():
    # A-B, B-C and A-C arise from additive base scores and additive proxy scores.
    # The interval crosses or touches zero in each short pair, but not in A-C.
    base = np.array([2.0, 2.0, 4.0])
    proposals = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 4]])
    assert_array_equal(proposals[0] + proposals[1], proposals[2])
    a = adjust_contrast(base, proposals)
    assert_array_equal(a.corrected, [2, 2, 6])
    assert a.corrected[0] + a.corrected[1] != a.corrected[2]


def test_wide_rank_deficient_readouts_against_augmented_least_squares():
    # More genes per block than libraries, with perfectly collinear columns.
    rng = np.random.default_rng(10)
    x = rng.normal(size=(5, 1)) @ np.arange(1, 29)[None, :]
    y = rng.normal(size=(5, 1))
    training = {
        "x": x,
        "y": y,
        "genes": [f"gene{i}" for i in range(x.shape[1])],
        "study": ["a", "a", "b", "b", "b"],
        "embedding_genes": ["gene0"],
        "targets": ["reserved"],
        "penalty": 0.73,
    }
    b = fit_shadow(**training)
    query = rng.normal(size=(7, x.shape[1]))
    prediction = b.transform(sparse.csr_matrix(query), b.genes)
    assert prediction.shape == (7, 1, 3)

    def center(v):
        a, c = v[:2], v[2:]
        return np.vstack([a - a.mean(0), c - c.mean(0)])

    for k in range(3):
        mask = b.block == k
        z = center(x[:, mask])
        lam = training["penalty"] * np.linalg.norm(z, "fro") ** 2 / len(x)
        features = np.vstack((z, np.sqrt(lam) * np.eye(mask.sum())))
        outcome = np.vstack((center(y), np.zeros((mask.sum(), 1))))
        oracle = np.linalg.lstsq(features, outcome, rcond=None)[0]
        assert_allclose(prediction[..., k], query[:, mask] @ oracle, atol=1e-12, rtol=1e-11)


def test_shadow_rejects_overflow():
    x = np.arange(24, dtype=float).reshape(4, 6) * 1e170
    with pytest.raises(ValueError):
        fit_shadow(
            x,
            x[:, :1],
            list("abcdef"),
            ["a", "a", "b", "b"],
            embedding_genes=["a"],
            targets=["t"],
        )
