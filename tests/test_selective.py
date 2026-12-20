import json

import numpy as np
import pytest

from scpathaudit import SelectiveCorrection, fit_selective, movement_audit


def rows(values=(1, 1, 1), second=None):
    for j, vv in enumerate((values, values if second is None else second)):
        for k, v in enumerate(vv):
            yield j, k, np.array([[1.0 + v]]), np.ones((1, 1)), np.ones((1, 1, 3))


def test_monotone_and_exact():
    rule, audit = fit_selective(rows())
    assert rule.steps[4] == 4 and sum(rule.steps) == 4
    assert rule.predict([1], np.ones((1, 3))) == [2.0]
    assert SelectiveCorrection(**json.loads(json.dumps({"steps": rule.steps}))) == rule
    assert all(np.all(np.diff(a["worst"]) <= 1e-12) for a in audit if a["worst"])
    for n in range(5):
        assert fit_selective(rows((n / 4,) * 3))[0].steps[4] == n


def test_minimum_support_and_regime():
    assert not any(fit_selective(rows((1, 1)))[0].steps)
    assert not any(fit_selective(rows(second=(-0.2,) * 3))[0].steps)
    assert not any(fit_selective(rows((1, 1, -3.0)))[0].steps)
    assert fit_selective(rows((1, 1, -3.0)), delete_one=False)[0].steps[4] == 4
    assert fit_selective(rows((1, 1, -3.0)), common=True)[0].steps == (4,) * 8
    assert not any(fit_selective(rows((0.125,) * 3))[0].steps)


def test_loss_identity_and_oracle():
    rng = np.random.default_rng(168)
    d, p, m = rng.normal(size=(3, 173, 7))
    m[0] = 0
    for t in (np.ones_like(p), np.zeros_like(p), rng.random(size=p.shape)):
        a = movement_audit(d, p, m, t)
        error = abs(d - p - t * m)
        np.testing.assert_allclose(a["used"], abs(d - p) - error, atol=1e-12)
        np.testing.assert_allclose(a["irreducible"] + a["missed"], error, atol=1e-12)
        np.testing.assert_allclose(
            a["irreducible"],
            abs(d - np.clip(d, np.minimum(p, p + m), np.maximum(p, p + m))),
            atol=1e-12,
        )
        assert (a["available"] >= 0).all()


def test_sign_symmetry_and_zero():
    p = np.array([1.0, 0.0, -1.0, 0.0, 2.0, 0.2])
    e = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 2.0, 3.0],
            [-1.0, 1.0, 0.0],
            [0.7, 0.9, -1.0],
            [2.0, -1.0, -1.0],
            [-2.0, -2.0, -2.0],
        ]
    )
    m = SelectiveCorrection((0, 1, 2, 3, 4, 3, 2, 1))
    a = m.decide(p, e)
    assert a["dose"][0] == 0 and a["prediction"][0] == 1
    np.testing.assert_array_equal(m.predict(-p, -e), -m.predict(p, e))
    np.testing.assert_array_equal(m.predict(p, e[:, ::-1]), m.predict(p, e))
    np.testing.assert_allclose(m.predict(5 * p, 5 * e), 5 * m.predict(p, e))


@pytest.mark.parametrize("z", [(0,) * 7, (1.0,) * 8, (-1,) * 8, (5,) * 8, (True,) * 8])
def test_invalid_steps(z):
    with pytest.raises(ValueError):
        SelectiveCorrection(z)


def test_training_checks():
    a = list(rows())
    for z in [[], a[1:], a + a, a[:3]]:
        with pytest.raises(ValueError):
            fit_selective(z)
    with pytest.raises(ValueError):
        movement_audit([1], [1], [2], [2])
    with pytest.raises(ValueError):
        movement_audit([1], [1], [2], [1, 1])
    with pytest.raises(ValueError):
        SelectiveCorrection((0,) * 8).predict([1], [[1, 2]])
    with pytest.raises(ValueError):
        SelectiveCorrection((0,) * 8).predict([1], [[np.nan, 1, 2]])
    with pytest.raises(ValueError):
        fit_selective(rows((-1, -1, -1)))
