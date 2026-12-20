"""End-to-end checks for the examples printed in the Chinese introduction."""
from pathlib import Path
import subprocess
import csv
import json
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    return subprocess.check_output([sys.executable, *args], cwd=ROOT, text=True)


def test_example_pairs(tmp_path):
    dest = tmp_path / "pair-output"
    run("-m", "scpathaudit.cli", "pairs", "--input", "examples/paired.tsv",
        "--positive", "left", "--negative", "right", "--out", str(dest))
    with (dest / "error_budget.tsv").open(encoding="utf-8-sig") as handle:
        r = next(csv.DictReader(handle, delimiter="\t"))
    vals = [float(r[k]) for k in ("attenuation", "overshoot", "reversal", "skill")]
    assert vals == pytest.approx([0.30, 0.10, 0.20, 0.40])


def test_example_graph():
    data = json.loads(run("-m", "scpathaudit.bounds", "--input", "examples/contrasts.tsv"))
    assert data["joint_skill"] == pytest.approx(0.875)
    assert data["pair_skill"] == pytest.approx(0.9375)


def test_use_permutation(tmp_path):
    demo = json.loads(run("analysis/use_recovery.py", "--demo"))
    assert demo["permutations"] == 24
    p = tmp_path / "input.tsv"
    p.write_text("method\tcount\tskill\na\t5\t0.5\nb\t4\t0.4\nc\t2\t0.1\n", encoding="utf8")
    result = json.loads(run("analysis/use_recovery.py", "--input", str(p)))
    assert result["rho"] == pytest.approx(1.0)
    assert result["extreme"] == 2
    assert result["p_reference"] == pytest.approx(1 / 3)
