"""Tiny artificial reference, with no patient data."""

import numpy as np

from scpathaudit import fit_selective, movement_audit

ref = [
    (r, s, np.array([[1.5]]), np.ones((1, 1)), np.ones((1, 1, 3)))
    for r in (0, 1)
    for s in range(4)
]
rule, audit = fit_selective(ref)
p = np.array([1.0, 1.0])
proposals = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])
z = rule.decide(p, proposals)
assert z["dose"].tolist() == [0.5, 0.0]
print("Doses", z["dose"], "predictions", z["prediction"])
print("Held-out audit", movement_audit([1.3, 1.2], p, z["step"], z["dose"]))
