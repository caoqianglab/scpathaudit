import numpy as np
import pytest
from scpathaudit import (
    AbsoluteCalibration,
    ShiftCalibration,
    fit_calibration,
    fit_absolute,
    adjust_contrast,
)


def data():
    rng = np.random.default_rng(1234)
    return [
        (j, k, rng.normal(size=(r, 4)), rng.normal(size=(r, 4)), rng.normal(size=(r, 4, 3)))
        for j in (0, 1)
        for k, r in [("u", 10), ("v", 4)]
    ]


@pytest.mark.parametrize("regime", [0, 1, 2])
def test_exact(regime):
    blocks = data()
    m = fit_absolute(blocks)
    coef = [m.supported, m.missing, m.pooled][regime]

    def risk(alpha):
        errs = []
        for j, _, d, p, e in blocks:
            if regime != 2 and regime != j:
                continue
            a = adjust_contrast(p, e).corrected
            b = p + np.median(e, axis=-1)
            errs.append(
                np.mean(np.abs(d - ((1 - alpha) * a + alpha * b)).sum(0) / np.abs(d).sum(0))
            )
        return np.mean(errs)

    assert risk(coef) <= min(risk(x) for x in np.linspace(0, 1, 301)) + 1e-12


@pytest.mark.parametrize("fit", [fit_calibration, fit_absolute])
def test_missing(fit):
    with pytest.raises(ValueError):
        fit(data()[:3])
    with pytest.raises(ValueError):
        fit([(j, "", d, p, e) for j, _, d, p, e in data()])
    with pytest.raises(ValueError):
        fit(data() + data())


def test_change_direction():
    m = AbsoluteCalibration(1, 0, 0.1)
    assert m.predict(0.1, [-1, -1, -1], 0) < 0
    assert m.predict(0.1, [-1, -1, -1], 0, bounded=True) == 0.05
    assert np.isclose(m.predict(0.1, [-1, -1, -1], 1), 0.05)
    with pytest.raises(ValueError):
        m.predict(0.1, [1, 2, 3], 1.1)


def test_immutability():
    v = [1, 2, 3]
    m = ShiftCalibration(v, v, v, 1.0)
    v[0] = 5
    assert m.missing[0] == 1


def test_scale_overflow():
    with pytest.raises(FloatingPointError):
        fit_calibration([(j, k, d * 1e200, p, e) for j, k, d, p, e in data()])
