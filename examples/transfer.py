"""Run a tissue-disjoint transfer on artificial data after installation."""

import tempfile
from pathlib import Path

from scpathaudit import Cohort, Config, prepare, read_panels, score_libraries, transfer
from scpathaudit.demo import make_demo

with tempfile.TemporaryDirectory() as root:
    inputs = make_demo(Path(root) / "example")
    x = Cohort.load(inputs)
    panels = read_panels(inputs / "panels.tsv")

    def subset(tissue):
        mask = x.obs["tissue"] == tissue
        return Cohort(x.counts[mask], x.genes, {k: v[mask] for k, v in x.obs.items()})

    train = subset("T0")
    future = subset("T1")
    result = transfer(train, future, panels, Config(40, 8, 10), exclude_tissue=True)
    print("Frozen fit", result.model_hash)
    actual = prepare(future, panels)
    scores = score_libraries(actual, list(range(len(actual.y))), result.predictions["knn"], "knn")
    print(scores[0])
