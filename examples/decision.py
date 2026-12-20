"""Synthetic illustration. Fit a development policy before looking at the test data."""

import numpy as np

import scpathaudit as sa

methods = ["PCA", "mapper", "encoder"]
train = np.array([1.0, -2.0, 1.0, 3.0, -1.0, 2.0])
predictions = train[:, None] * np.array([1.0, 0.6, 0.9])
choice = sa.select_method(
    train,
    predictions,
    list("AAABBB"),
    list("123456"),
    methods,
    [[0.04, 0.17, 0.18], [0.06, 0.12, 0.10]],
    [0.3, 0.7, 0.4],
)
print(choice)
# Independent evaluation begins here.
external = np.array([1.0, -1.0, 2.0])
estimated = np.array([0.5, -0.6, 1.3])
print("Fixed policy", sa.contrast_budget(external, choice.factor * estimated))
print("Descriptive ceiling", sa.scale_audit(external, estimated))
