"""Synthetic data. Use a separate evaluation study in real applications."""

import numpy as np
from scpathaudit import donor_capacity, fit_context

rng = np.random.default_rng(20_261_220)
d, p = rng.normal(size=(2, 48, 3))
e = rng.normal(size=(48, 3, 3))
features = rng.random((48, 3, 3))
model = fit_context([(d, p, e, features)], quadratic=True)
print("Example coefficients", model.weights)
# Holding the endpoints fixed, estimate retrospective limits on different data.
bounds = donor_capacity([1.0, 0.0], [0.0, 0.0], [1.0, 1.0], [0, 0], [1, 2], [0, 0, 0])
print("Conditional upper bounds", bounds)
assert np.isclose(bounds["shared"], 0.5)
