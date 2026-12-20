import numpy as np
import pytest

from scpathaudit import contrast_budget, contrast_metrics


def test_signed_penalties():
    x = np.array([3, 2, -4, 0, 1.0])
    y = np.array([1, 4, 1, 2, 0.0])
    b = contrast_budget(x, y)
    assert b["attenuation_sum"][0] == 6
    assert b["overshoot_sum"][0] == 4
    assert b["reversal_sum"][0] == 2
    assert b["skill"][0] == pytest.approx(-0.2)
    assert b["skill"][0] == contrast_metrics(x, y)["skill"]


def test_identity():
    rng = np.random.default_rng(97)
    x, y = rng.normal(size=(2, 31, 500))
    x[:, 0] = 0
    b = contrast_budget(x, y)
    assert np.isnan(b["skill"][0])
    np.testing.assert_allclose(
        sum(b[k + "_sum"] for k in ("attenuation", "overshoot", "reversal")), np.abs(x - y).sum(0)
    )
    w = contrast_budget(5 * x, 5 * y)
    for k in ("attenuation", "overshoot", "reversal", "skill"):
        np.testing.assert_allclose(b[k], w[k], atol=1e-14, equal_nan=True)
    with pytest.raises(ValueError):
        contrast_budget(x, y[:1])
