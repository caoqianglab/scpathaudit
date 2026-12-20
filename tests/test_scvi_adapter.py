"""Optional scVI regression tests using synthetic counts only."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

if __package__ == "scpathaudit":
    from .scvi_adapter import FrozenSCVI, SCVIConfig, fit_scvi
elif importlib.util.find_spec("scvi_adapter") is not None:
    from scvi_adapter import FrozenSCVI, SCVIConfig, fit_scvi
else:
    from scpathaudit.scvi_adapter import FrozenSCVI, SCVIConfig, fit_scvi


class ConfigTests(unittest.TestCase):
    def test_invalid_budget(self):
        for options in ({"latent": 0}, {"seed": -1}, {"batch_size": 1}, {"warmup": 20}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SCVIConfig(**options)


@unittest.skipUnless(importlib.util.find_spec("scvi"), "Requires optional scvi-tools.")
class EncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        rng = np.random.default_rng(37)
        cls.train = csr_matrix(rng.poisson(2, (96, 32)))
        cls.query = csr_matrix(rng.poisson(3, (12, 32)))
        cls.genes = [f"gene_{j}" for j in range(32)]
        cls.batch = ["reference_a"] * 40 + ["reference_b"] * 56
        cls.config = SCVIConfig(latent=4, hidden=16, epochs=3, warmup=1, batch_size=32, threads=1)
        cls.model = fit_scvi(cls.train, cls.genes, cls.batch, cls.config, workdir=cls.temp.name)

    def test_reference_matches_native_posterior_mean(self):
        fitted = self.model.transform(self.train, self.genes)
        native = self.model.native_training_mean(np.arange(self.train.shape[0]))
        assert_allclose(fitted, native, atol=2e-6, rtol=1e-5)

    def test_query_independence_and_buffer_freeze(self):
        before = self.model.fingerprint()
        z = self.model.transform(self.query, self.genes)
        self.assertEqual(z.shape, (12, 4))
        singles = self.model.transform(self.query, self.genes, batch_size=1)
        backwards = self.model.transform(self.query[::-1], self.genes, placeholder=1)
        altered = self.query.toarray()
        altered[1:] = 31
        fixed = self.model.transform(altered, self.genes)[0]
        assert_allclose(z[0], fixed, atol=2e-6, rtol=1e-5)
        assert_allclose(z, singles, atol=2e-6, rtol=1e-5)
        assert_allclose(z, backwards[::-1], atol=2e-6, rtol=1e-5)
        self.assertEqual(before, self.model.fingerprint())

    def test_reference_checkpoint_round_trip(self):
        path = Path(self.temp.name) / "checkpoint"
        self.model.save(path)
        with self.assertRaises((ValueError, FileExistsError)):
            self.model.save(path)
        loaded = FrozenSCVI.restore(path, self.train, self.genes, self.batch)
        self.assertEqual(loaded.fingerprint(), self.model.fingerprint())
        assert_allclose(
            loaded.transform(self.query, self.genes),
            self.model.transform(self.query, self.genes),
            atol=2e-6,
        )

    def test_reject_inconsistent_counts_or_features(self):
        with self.assertRaises(ValueError):
            self.model.transform(self.query, self.genes[::-1])
        with self.assertRaises(ValueError):
            self.model.transform(self.query[:, 1:], self.genes)
        with self.assertRaises(ValueError):
            self.model.transform(self.query * 0.5, self.genes)
        with self.assertRaises(ValueError):
            self.model.transform(self.query, self.genes, placeholder=2)
        with self.assertRaises(ValueError):
            fit_scvi(self.train, self.genes, self.batch, self.config, excluded=self.genes[:1])


if __name__ == "__main__":
    unittest.main()
