"""Smoke checks for the standalone analysis scripts, with synthetic data only."""

import csv
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "analysis"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def call(name, out, *args):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / (name + ".py")), *args, "--out", str(out)],
        cwd=out.parent, capture_output=True, text=True, timeout=90,
    )


def test_geometry_demo(tmp_path):
    out = tmp_path / "geometry"
    result = call("check_geometry", out, "--demo", "--draws", "4")
    assert result.returncode == 0, result.stderr
    assert len(rows(out / "graph_resampling.tsv")) == 4
    assert len(rows(out / "donor_deletion.tsv")) == 5
    assert len(rows(out / "optimal_face.tsv")) == 6
    assert float(rows(out / "lp_certificate.tsv")[0]["duality_gap"]) < 1e-7
    assert float(rows(out / "proposal_geometry.tsv")[0]["cost"]) == pytest.approx(1 / 16)


def test_study_demo(tmp_path):
    out = tmp_path / "studies"
    result = call("check_studies", out, "--demo")
    assert result.returncode == 0, result.stderr
    result = rows(out / "study_graphs.tsv")[0]
    assert float(result["cost"]) == pytest.approx(1 / 16)
    assert int(result["cycle_rank"]) == 2
    assert float(result["LP_difference"]) < 1e-7


def test_measurement_demo(tmp_path):
    out = tmp_path / "losses"
    result = call("solve18", out, "--demo")
    assert result.returncode == 0, result.stderr
    witness = rows(out / "witness18.tsv")
    assert [v["layout"] for v in witness] == ["row", "diagonal"]
    assert [1 - float(v["graph1"]) for v in witness] == pytest.approx([15 / 16, 14 / 16])
    assert [v["side"] for v in rows(out / "fits.tsv")] == ["A", "B", "full"]
    assert call("solve18", out, "--demo").returncode != 0


def test_invalid_local_inputs(tmp_path):
    out = tmp_path / "results"
    (tmp_path / "predictions.tsv").write_text("study\tmethod\nx\ty\n", encoding="utf-8")
    result = call("solve18", out, "--input", str(tmp_path))
    assert result.returncode != 0
    assert "missing columns" in result.stderr
    assert not out.exists()
