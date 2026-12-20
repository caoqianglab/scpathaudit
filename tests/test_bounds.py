"""Regression checks for the specimen-level bounds, using synthetic comparisons."""

import json

import numpy as np
import pytest

from scpathaudit.bounds import demonstration, main, recovery_bounds


def test_same_triples_different_limits():
    results = demonstration()
    for x in results.values():
        assert (x["pairs"], x["specimens"], x["cycle_rank"]) == (6, 5, 2)
        assert x["initial_skill"] == pytest.approx(10 / 16)
        assert x["pair_skill"] == pytest.approx(15 / 16)
        assert x["pair_l2"] == pytest.approx(np.sqrt(0.5 / 48))
        assert x["l1_duality_gap"] < 1e-8 and x["squared_l2_gap"] < 1e-8
    a, b = results["row"], results["diagonal"]
    assert a["joint_skill"] == pytest.approx(15 / 16)
    assert b["joint_skill"] == pytest.approx(14 / 16)
    assert a["joint_l2"] == pytest.approx(np.sqrt(0.5 / 48))
    assert b["joint_l2"] == pytest.approx(np.sqrt(1 / 48))
    assert b["consistency_cost"] == pytest.approx(1 / 16)
    assert b["joint_skill"] < 29 / 32 < a["joint_skill"]


def test_forest_and_reversed_orientation():
    x = recovery_bounds([0, 2, 5], [1, 1, 3], [1, -3, 0], [0, -2, 1], [2, -2, 1])
    y = recovery_bounds([1, 2, 3], [0, 1, 5], [-1, -3, 0], [0, -2, -1], [-2, -2, -1])
    assert x == pytest.approx(y)
    assert x["cycle_rank"] == 0
    assert x["pair_skill"] == x["joint_skill"] == pytest.approx(0.75)
    assert x["pair_l2"] == x["joint_l2"]


def test_zero_step_and_disconnected_cycles():
    a = [0, 1, 2, 3, 4, 5]
    b = [1, 2, 0, 4, 5, 3]
    v = recovery_bounds(a, b, [4, -3, -1, 2, 2, -4], [0] * 6, [0] * 6)
    assert v["cycle_rank"] == 2
    assert v["initial_skill"] == v["joint_skill"] == 0
    assert v["joint_l2"] == pytest.approx(1)


@pytest.mark.parametrize("scale", [1e-12, 1.0, -1.0, 1e12])
def test_scale_and_order(scale):
    idx = [5, 4, 3, 0, 1, 2]
    a = np.array([0, 0, 1, 1, 2, 2])[idx]
    b = np.array([3, 4, 3, 4, 3, 4])[idx]
    d = np.array([2, 2, 2, 2, 4, 4])[idx]
    u = np.array([1, 0.5, 0.5, 1, 1, 1])[idx]
    v = recovery_bounds(a, b, d * scale, (d - 1) * scale, u * scale)
    assert v["joint_skill"] == pytest.approx(14 / 16)
    assert v["joint_l2"] == pytest.approx(np.sqrt(1 / 48))


@pytest.mark.parametrize("key", ["d", "raw"])
def test_reject_nonclosing_cycle(key):
    args = dict(left=[0, 1, 2], right=[1, 2, 0], d=[1, 1, -2], raw=[0] * 3, step=[1] * 3)
    args[key] = [1, 1, 1]
    with pytest.raises(ValueError, match="inconsistent"):
        recovery_bounds(**args)


@pytest.mark.parametrize(
    "replacement",
    [
        {"d": [0, 0]},
        {"d": [1, np.nan]},
        {"left": [" ", "b"]},
        {"left": [None, "b"]},
        {"right": ["a", "z"]},
        {"right": ["b", "a"]},
        {"right": [np.nan, "c"]},
        {"step": [1]},
        {"raw": [np.inf, 0]},
        {"raw": [0, 1j]},
        {"raw": [[1], [1]]},
    ],
)
def test_invalid_data(replacement):
    args = dict(left=["a", "b"], right=["c", "c"], d=[1, 1], raw=[0, 0], step=[1, 1])
    with pytest.raises(ValueError):
        recovery_bounds(**(args | replacement))


def test_cli(tmp_path, capsys):
    main([])
    assert json.loads(capsys.readouterr().out)["diagonal"]["joint_skill"] == 0.875
    tsv = tmp_path / "contrasts.tsv"
    header = "left\tright\td\traw\tstep\n"
    tsv.write_text(header + "A\tB\t2\t1\t0.5\n", encoding="utf-8-sig")
    main(["--input", str(tsv)])
    assert json.loads(capsys.readouterr().out)["joint_skill"] == 0.75
    for text in (header, header + "A\tB\t2\t1\n", header + "A\tB\t2\t1\t\n", "x\ty\n"):
        tsv.write_text(text, encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(["--input", str(tsv)])
        assert exc.value.code == 2
