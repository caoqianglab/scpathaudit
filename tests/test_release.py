import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from scpathaudit import (
    Cohort,
    Config,
    aggregate_libraries,
    decompose,
    prepare,
    read_panels,
    transfer,
)
from scpathaudit.cli import main
from scpathaudit.data import read_rows, write_rows
from scpathaudit.demo import make_demo


@pytest.fixture
def bundle(tmp_path):
    d = make_demo(tmp_path / "fake")
    a = Cohort.load(d)

    def split(flag):
        sel = (a.obs["tissue"] == "T0") == flag
        return Cohort(a.counts[sel], a.genes, {k: x[sel] for k, x in a.obs.items()})

    return split(True), split(False), read_panels(d / "panels.tsv")


def test_mask_and_transfer(bundle):
    a, b, p = bundle
    alt = b.counts.toarray()
    alt[:, :6] += 500
    c = replace(b, counts=alt)
    np.testing.assert_array_equal(prepare(b, p).x.toarray(), prepare(c, p).x.toarray())
    x, y = [transfer(a, q, p, Config(35, 6, 7), exclude_tissue=True) for q in [b, c]]
    assert x.model_hash == y.model_hash
    assert not set(p["example"]) & set(x.features)
    for m in x.predictions:
        np.testing.assert_array_equal(x.predictions[m], y.predictions[m])
        assert np.isfinite(x.predictions[m]).all()
    assert np.all(x.neighbors < a.counts.shape[0])


@pytest.mark.parametrize("field", ["study", "donor", "library", "cell", "tissue"])
def test_transfer_overlap(bundle, field):
    a, b, p = bundle
    b.obs[field][0] = a.obs[field][0]
    with pytest.raises(ValueError, match="shared"):
        transfer(a, b, p, Config(35, 6, 7), exclude_tissue=True)


def test_cli(tmp_path):
    out = tmp_path / "out"
    main(["demo", "--out", str(out)])
    meta = json.loads((out / "run.json").read_text())
    for f, h in meta["results"].items():
        assert hashlib.sha256((out / f).read_bytes()).hexdigest() == h
    assert len(read_rows(out / "folds.tsv")) == 14
    rows = read_rows(out / "libraries.tsv")
    assert len(rows) == 192
    effects = decompose(rows)
    for r in effects:
        assert r["fit"] + r["reference"] == pytest.approx(r["change"])
    with pytest.raises(ValueError):
        aggregate_libraries(rows + [rows[0]])
    with pytest.raises(ValueError):
        decompose(rows[1:])
    with pytest.raises(SystemExit):
        main(["demo", "--out", str(out)])
    assert meta == json.loads((out / "run.json").read_text())
    with pytest.raises(SystemExit):
        main(
            [
                "audit",
                "--input",
                str(out / "input"),
                "--panels",
                str(out / "input/panels.tsv"),
                "--out",
                str(tmp_path / "invalid"),
            ]
        )
    assert not (tmp_path / "invalid").exists()


def test_pairs(tmp_path):
    f = tmp_path / "p.tsv"
    dest = tmp_path / "answer"
    write_rows(
        f,
        [
            {"donor": d, "region": r, "observed": x, "predicted": z}
            for d, r, x, z in [("a", "P", 4, 2), ("a", "N", 1, 1), ("b", "N", 6, 2)]
        ],
    )
    main(["pairs", "--input", str(f), "--positive", "P", "--negative", "N", "--out", str(dest)])
    r = read_rows(dest / "contrasts.tsv")[0]
    assert r["excluded"] == "1" and float(r["skill"]) == pytest.approx(1 / 3)
    assert json.loads((dest / "run.json").read_text())["incomplete"] == ["b"]


def test_donor_weight():
    rows = [
        {
            "scope": "study",
            "study": "s",
            "tissue": "t",
            "panel": "p",
            "method": "m",
            "library": str(i),
            "donor": d,
            "rho": r,
            "partial": "",
            "mae": 1,
        }
        for i, (d, r) in enumerate([("a", 1.0), ("a", 1.0), ("b", 0.0)])
    ]
    r = aggregate_libraries(rows)[0]
    assert r["rho"] == 0.5 and np.isnan(r["partial"]) and r["partial_libraries"] == 0
