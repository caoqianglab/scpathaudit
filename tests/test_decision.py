import numpy as np
import pytest

from scpathaudit import fit_scale, scale_audit, select_method


def test_flat_and_saturated():
    assert fit_scale([1, 1], [0, 0]) == 1
    assert fit_scale([1, 1], [1, -1]) == 0.5
    assert fit_scale([4, 3], [1, 1]) == 2
    assert fit_scale([4, 3], [1, 1], bounds=(0, np.inf)) == 3
    assert scale_audit([1, 2], [0, -1])["sign_floor"] == 1
    assert scale_audit([1, 2], [0, -1])["ceiling"] == 0


def test_scaling_and_sign():
    x = [1, -2, 3]
    r = scale_audit(x, np.array(x) * 0.25)
    assert r["reducible"] == 0.75 and r["residual"] == 0
    assert r["oracle_scale"] == 4
    assert r["skill"] == 0.25
    assert scale_audit(x, [1, 2, 3])["sign_floor"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "d,p,s,b",
    [
        ([], [], None, (0, 1)),
        ([0], [1], None, (0, 1)),
        ([0, 1], [1, 1], ["a", "b"], (0, 1)),
        ([1], [float("inf")], None, (0, 1)),
        ([1], [2], ["a", "b"], (0, 1)),
        ([1], [1], None, (-1, 2)),
        ([1], [1], None, (1, 0.4)),
        ([2], [1], None, (0, np.nan)),
        ([1], [1, 1], None, (0, 2)),
        ([[1]], [[2]], None, (0, 1)),
    ],
)
def test_invalid(d, p, s, b):
    with pytest.raises(ValueError):
        fit_scale(d, p, s, b)


def test_global_optimum():
    rng = np.random.default_rng(90)
    for _ in range(100):
        d, p = rng.normal(size=(2, 11))
        p[0] = 0
        s = ["A"] * 3 + ["B"] * 8
        f = fit_scale(d, p, s)
        candidates = np.r_[0.5, 2, np.clip(d[1:] / p[1:], 0.5, 2)]

        def loss(a, d=d, p=p):
            t = abs(d - a * p)
            return 0.5 * (sum(t[:3]) / sum(abs(d[:3])) + sum(t[3:]) / sum(abs(d[3:])))

        assert loss(f) == pytest.approx(min(map(loss, candidates)))
        a = scale_audit(d, p, s)
        assert a["skill"] + a["reducible"] + a["residual"] == pytest.approx(1)
        assert a["sign_floor"] <= a["residual"] + 1e-12
        assert a["reducible"] >= -1e-12


def data():
    return dict(
        observed=[1, 1, 2, 2],
        predictions=[[1, 1, 1]] * 4,
        methods=["PCA", "b", "c"],
        study=["B", "B", "A", "A"],
        donor=list("1234"),
        mixing=[[0, 1, 1], [0, 1, 1]],
        baseline=[3, 0, 1],
    )


def test_select_abstain():
    k = data()
    assert select_method(**k).abstained
    k.update(observed=[1, 1, 1.5, 1.5])
    z = select_method(**k)
    assert not z.abstained and z.method == "c"
    assert z.studies == ("A", "B")
    assert z.transfer[1] == pytest.approx((2 / 3, 0.5))
    assert select_method(**k, require_mixing=False).method == "PCA"
    k.update(mixing=[[0, 1, 0], [0, 1, 1]])
    assert select_method(**k).method == "b"


@pytest.mark.parametrize(
    "name,value",
    [
        ("study", ["A"] * 4),
        ("study", ["A", "B"]),
        ("donor", ["X"] * 4),
        ("methods", ["x", "y", "z"]),
        ("baseline", [1, 1]),
        ("mixing", [[1] * 3]),
        ("predictions", [[2, 2, 2]] * 3),
    ],
)
def test_bad_selection(name, value):
    spec = data()
    spec[name] = value
    with pytest.raises(ValueError):
        select_method(**spec)
