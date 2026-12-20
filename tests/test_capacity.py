import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scpathaudit import (
    donor_capacity,
    fit_context,
    pair_context,
    neighborhood_context,
    adjust_contrast,
)


def test_known_donor_ceiling():
    # One shared node is scored as high for one edge and low for the other.
    r = donor_capacity([1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0, 0], [1, 2], [0, 0, 0])
    assert np.allclose(
        [r[k] for k in ("common", "ordered", "shared", "independent")], [0, 0, 0.5, 1]
    )
    u = donor_capacity(
        [1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0, 0], [1, 2], [0, 1, -1], weight=[2, 1]
    )
    assert np.isclose(u["ordered"], 0.75)
    assert np.isclose(u["shared"], 0.75)


def test_increasing_constraint_and_scaling():
    g = np.arange(5)
    i, j = np.triu_indices(5, 1)
    rng = np.random.default_rng(12)
    a, b, d = rng.normal(size=(3, 10))
    u = donor_capacity(d, a, b, i, j, g)
    v = donor_capacity(-d, -a, -b, j, i, g, weight=np.full(len(i), 4))
    assert np.allclose(list(u.values()), list(v.values()))
    assert min(np.diff(list(u.values()))) >= -1e-7
    assert u["common"] >= max(1 - abs(x - d).sum() / abs(d).sum() for x in [a, b]) - 1e-7


@pytest.mark.parametrize(
    "args",
    [
        ([0], [0], [1], [0], [0], [0]),
        ([1], [0], [1], [-1], [0], [0]),
        ([1], [0], [1], [0], [3], [0]),
        ([1], [np.inf], [2], [0], [0], [0]),
        ([2], [1], [1, 1], [0], [0], [0]),
    ],
)
def test_bad_capacity(args):
    with pytest.raises(ValueError):
        donor_capacity(*args)


def test_projection_fractions():
    n = np.array([[0, 1, 2], [3, 4, 5]])
    z = neighborhood_context(n, ["A", "B", "A", "B", "B", "B"], [0, 0, 0, 1, 1, 1], 2)
    assert np.allclose(z, [[2 / 3, 1, 0], [1, 0, 1]])
    x = pair_context([[0]], np.zeros((1, 1, 3)), z[:1], z[1:])
    assert np.allclose(x, [[[5 / 6, 1, 0]]])
    y = pair_context([[0]], np.zeros((1, 1, 3)), z[:1], z[:1])
    assert y[0, 0, 1] == 0


def test_branch_exact_quadratic_solution():
    rng = np.random.default_rng(18)
    d, p = rng.normal(size=(2, 64, 4))
    e = rng.normal(size=p.shape + (3,))
    x = rng.random(e.shape)
    a = adjust_contrast(p, e).corrected
    t = p + np.median(e, axis=-1) - a
    w = 1 / abs(d).sum(0) / 4
    cfg = fit_context([(d, p, e, x)], quadratic=True)
    cx = (x > cfg.thresholds) @ np.array([4, 2, 1])
    mass = (abs(t) * w).sum() / 8
    for k, v in enumerate(cfg.weights):

        def value(z, ix=cx == k):
            return (abs(d - a - z * t) * ix * w).sum() + mass * (z - cfg.pooled) ** 2 / 2

        ref = minimize_scalar(value, bounds=[0, 1.5], method="bounded")
        assert value(v) <= ref.fun + 1.0e-7
    assert np.allclose(cfg.predict(p, e, x), -cfg.predict(-p, -e, x))
    assert np.allclose(cfg.predict(p, e, x, pooled=True), a + cfg.pooled * t)
    assert np.allclose(cfg.predict(p, e, x), a + np.asarray(cfg.weights)[cx] * t)


def test_flat_branch():
    p = np.ones((5, 3))
    e = np.zeros((5, 3, 3))
    cfg = fit_context([(p, p, e, e)], active=())
    assert cfg.pooled == 0 and np.array_equal(cfg.predict(p, e, e), p)


def test_permuted_summaries_are_equivariant():
    rng = np.random.default_rng(5)
    d, p = rng.normal(size=(2, 50, 4))
    e = rng.normal(size=p.shape + (3,))
    x = rng.random(e.shape)
    a = fit_context([(d, p, e, x)])
    b = fit_context([(d[::-1], p[::-1], e[::-1], x[::-1])])
    assert np.allclose(a.weights, b.weights)


def test_bad_neighbors():
    with pytest.raises(ValueError):
        neighborhood_context([[0, 0]], [0], [0])
    with pytest.raises(ValueError):
        neighborhood_context([[-1, 1]], [0, 1], [0, 1])
    with pytest.raises(ValueError):
        pair_context([[1.0]], [[[1.0, 2.0, 1.0]]], [[0.4, 0.1]], [[0.5, 1.0]])
    with pytest.raises(ValueError):
        fit_context([], active=(1, 1))
