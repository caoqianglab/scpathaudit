"""Synthetic inputs. No external cohort data or weights required."""

import numpy as np
from scpathaudit import fit_absolute, fit_gate, fit_calibration

rng = np.random.default_rng(17)
study = np.repeat(["A", "B", "C", "D"], 4)
tissue = np.repeat(["bone", "disc"], 8)
training = rng.uniform(0.1, 0.5, (16, 15))
training[:8, :4] += 2
training[8:, 4:8] += 2
gate = fit_gate(training, study, tissue)
# Substitute study-omitted training predictions and reserve contrasts in a real study.
simulations = []
for regime in range(2):
    for s in np.unique(study):
        p = rng.normal(size=(6, 2))
        e = rng.normal(size=(6, 2, 3))
        d = p + e.mean(-1) * (1 - regime * 0.5)
        simulations.append((regime, s, d, p, e))
test = rng.uniform(0.1, 0.5, (2, 15))
score = gate.score(test, training).mean()
for model in (fit_calibration(simulations), fit_absolute(simulations)):
    print(type(model).__name__, model.predict([0.6], [[0.2, 0.04, -0.1]], score))
