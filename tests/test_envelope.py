import numpy as np
import pytest
from scpathaudit import gate_envelope


def test_endpoints_and_flat_pairs():
    out = gate_envelope([1, -2, 1], [0, -3, 0], [2, 0, 0], [0, -2, 0])
    assert out == dict(
        pairs=3, sensitive=2, floor=0, ceiling=0.75, width_bound=1.25, achieved=0.5, room=0.25
    )


def test_symmetry_and_grid():
    rng = np.random.default_rng(12)
    d, a, b = rng.normal(size=(3, 40))
    v = np.clip(a, -1, 1)
    z = np.clip(b, -1, 1)
    out = gate_envelope(d, v, z)
    assert out == gate_envelope(d, z, v)
    g = np.linspace(0, 1, 50001)[:, None]
    err = np.abs(d - np.clip(a + g * (b - a), -1, 1))
    for k, fn in [("ceiling", np.min), ("floor", np.max)]:
        assert abs(out[k] - (1 - fn(err, axis=0).sum() / abs(d).sum())) < 5.0e-5
    assert out["ceiling"] - out["floor"] <= out["width_bound"] + 1.0e-12


@pytest.mark.parametrize(
    "args",
    [
        ([], [], []),
        ([0], [1], [2]),
        ([np.nan], [1], [2]),
        ([1], [1], [2, 3]),
        ([1], [1], [2], [3]),
        ([1, 2], [1, 1], [2, 2], [1]),
        ([[1]], [[1]], [[1]]),
        ([1j], [1], [1]),
    ],
)
def test_invalid(args):
    with pytest.raises(ValueError):
        gate_envelope(*args)
