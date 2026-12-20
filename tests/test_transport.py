import numpy as np
import pytest

from scpathaudit import transport_audit


def test_expansion():
    r = transport_audit([1, 2], [0.5, 1], 2.0)
    assert r["lower"] == 1 and r["upper"] == pytest.approx(3)
    assert r["loss_change"] == -0.5
    r = transport_audit([1, 2], [2, 4], 2)
    assert r["upper"] == 1 and r["lower"] == 0
    assert r["lower_bound"] == r["loss_change"] == 2


def test_flat():
    r = transport_audit([1, 1], [0, 0], 10)
    assert r["lower"] == 0 and np.isinf(r["upper"]) and r["loss_change"] == 0
    r = transport_audit([1, 3], [1, 1], 10)
    assert r["lower"] == 1 and r["upper"] == pytest.approx(3)
    r = transport_audit([1, -1], [1, -1], 1.5)
    assert r["lower"] == r["upper"] == 1 and r["lower_bound"] == 0.5


def test_grid():
    rng = np.random.default_rng(472)
    for _ in range(120):
        d, p = rng.normal(size=(2, 18))
        if rng.random() > 0.5:
            p[:3] = d[:3]
        a = rng.uniform(0, 4)
        r = transport_audit(d, p, a)
        assert r["loss_change"] >= r["lower_bound"] - 1e-12
        grid = np.linspace(0, 4, 501)
        err = abs(d - p * grid[:, None]).sum(1) - abs(d - p).sum()
        assert np.all(err[(grid >= r["lower"]) & (grid <= r["upper"])] < 1e-10)
        assert np.all(err[(grid < r["lower"]) | (grid > r["upper"])] > -1e-10)
    for a in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            transport_audit([1], [1], a)
