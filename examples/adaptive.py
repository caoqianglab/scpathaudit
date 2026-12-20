"""Synthetic two-donor contrast with no query target measurements."""

import numpy as np

from scpathaudit import adjust_contrast, fit_shadow

rng = np.random.default_rng(7)
genes = [f"g{i}" for i in range(15)]
train = rng.uniform(size=(16, 15))
y = train[:, [6]] + train[:, [12]]
bridge = fit_shadow(
    train, y, genes, np.repeat(["A", "B"], 8), embedding_genes=genes[:3], targets=["masked"]
)
q = rng.uniform(size=(2, 15))
distance = np.linalg.norm(q[:, None, :3] - train[None, :, :3], axis=2)
ix = np.argsort(distance, axis=1)[:, :4]
p = y[ix].mean(1)
e = bridge.transform(q, genes) - bridge.transform(train, genes)[ix].mean(1)
result = adjust_contrast(p[0] - p[1], e[0] - e[1])
print("Step", result.step, "adjusted contrast", result.corrected)
