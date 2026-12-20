"""Toy ordinal validation. Run from the source checkout after installation."""

import numpy as np

from scpathaudit import contrast_budget, ordinal_by_donor

grade = [0, 1, 2, 0, 1, 2]
donor = ["A"] * 3 + ["B"] * 3
observed = [1, 2, 3, 2, 3, 5]
predicted = [1, 1.5, 2, 2, 3, 3.5]
rows = ordinal_by_donor(donor, grade, predicted)
print("Per-donor agreement", rows)
truth = ordinal_by_donor(donor, grade, observed)


def slopes(a):
    return np.array([r["slope"] for r in a])


print("Slope errors", contrast_budget(slopes(truth), slopes(rows)))
