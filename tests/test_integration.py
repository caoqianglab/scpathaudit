import importlib.util

import numpy as np
import pytest

import scpathaudit as sa
from scpathaudit.demo import make_demo


@pytest.fixture
def demo(tmp_path):
    d = make_demo(tmp_path / "toy")
    return sa.Cohort.load(d), sa.read_panels(d / "panels.tsv")


def test_identity_and_invariance():
    z = np.arange(120).reshape(40, 3)
    q = z[1:4] + 0.25
    ref = sa.ReferenceMap(z, z + 1.0)
    z[:] = -500
    assert not ref.source.flags.writeable
    np.testing.assert_allclose(ref.project(q), q + 1)
    np.testing.assert_allclose(ref.project(q[:1]), ref.project(q)[0:1])
    np.testing.assert_allclose(ref.project(q[::-1]), ref.project(q)[::-1])
    with pytest.raises(ValueError):
        ref.project(q, -1)
    with pytest.raises(ValueError):
        sa.ReferenceMap(z, z[:2])
    with pytest.raises(ValueError):
        sa.ReferenceMap(z, z, True)


def test_concordance():
    q = sa.concordance([1, 1, 2], [9, 10, 10])
    assert q["comparisons"] == 2 and q["concordance"] == 0.75
    assert np.isnan(sa.concordance([2, 2], [1, 2])["concordance"])
    assert sa.concordance([1, 2, 3], [3, 2, 1])["concordance"] == 0
    with pytest.raises(ValueError):
        sa.concordance([1, np.nan], [2, 3])


def test_donor_repeats():
    rows = sa.ordinal_by_donor(["A", "A", "A", "B"], [1, 1, 2, 2], [1, 3, 6, 4])
    assert rows[0]["slope"] == 4 and rows[0]["concordance"] == 1
    assert rows[1]["comparisons"] == 0 and np.isnan(rows[1]["slope"])


def test_graph():
    a = sa.graph_diagnostics(["A", "A", "B", "B"], [[0, 1], [0, 1]], [[2, 1], [0, 1]])
    np.testing.assert_allclose(a["mixing"], [1, 0])
    np.testing.assert_allclose(a["overlap"], [0.5, 1])
    with pytest.raises(ValueError):
        sa.graph_diagnostics(["A", "B"], [[0, 1]], [[1, 1]])


def test_baseline(demo):
    a, p = demo
    cfg = sa.Config(40, 8, 10)
    folds = list(sa.integrated_folds(a, p, config=cfg, held_out="S0"))
    assert len(folds) == 2
    r = next(sa.evaluate(sa.prepare(a, p), cfg))
    np.testing.assert_array_equal(r.neighbors, folds[0].neighbors)
    np.testing.assert_allclose(r.predictions["knn"], folds[0].predicted)
    for f in folds:
        assert set(a.obs["study"][f.train]).isdisjoint(a.obs["study"][f.query])
        assert set(f.neighbors.ravel()) <= set(f.train)
        assert set(f.selected).isdisjoint(p["example"])
    with pytest.raises(ValueError):
        list(sa.integrated_folds(a, p, held_out="missing"))
    with pytest.raises(ValueError):
        list(sa.integrated_folds(a, p, methods=("unknown",)))


@pytest.mark.parametrize(
    "backend,dependency", [("harmony", "harmonypy"), ("scanorama", "scanorama")]
)
def test_reference_integration(demo, backend, dependency):
    if importlib.util.find_spec(dependency) is None:
        pytest.skip("optional backend")
    a, p = demo

    def first():
        return next(
            sa.integrated_folds(
                a,
                p,
                config=sa.Config(40, 8, 10),
                held_out="S0",
                methods=[backend],
                harmony_clusters=5,
                scanorama_knn=5,
            )
        )

    r = first()
    x = a.counts.toarray()
    x[r.query[1:], :] += 15
    a.counts = type(a.counts)(x)
    t = first()
    assert t.projection_hash == r.projection_hash
    np.testing.assert_allclose(r.train_z, t.train_z, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(r.query_z[0], t.query_z[0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(r.predicted[0], t.predicted[0])
