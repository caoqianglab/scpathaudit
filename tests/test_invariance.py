"""Synthetic invariance and input validation tests for the public API."""

import itertools
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.stats import rankdata, spearmanr

from scpathaudit import (
    Cohort,
    Config,
    contrast_metrics,
    evaluate,
    factorial_effects,
    fit_projection,
    folds,
    nearest,
    paired_contrasts,
    prepare,
    rank_correlation,
    readout,
    score_libraries,
)

PANELS = {
    "signed": {"a": 1, "b": 1, "c": -1, "d": -1},
    "shared": {"d": 1, "e": 1, "unassayed": 1},
}
CONFIG = Config(features=8, dimensions=3, neighbors=4, seed=97, ridge=0.25)


def fixture():
    """Two studies per tissue, with one subject shared across tissues."""
    rng = np.random.default_rng(61)
    n = 48
    study = np.repeat(["oak", "elm", "iris", "sage"], 12)
    tissue = np.repeat(["stem", "leaf"], 24)
    library = np.repeat([f"lane{i}" for i in range(8)], 6)
    donor = np.repeat(["shared", "a", "b", "c", "shared", "d", "e", "f"], 6)
    obs = {
        "cell": [f"cell{i}" for i in range(n)],
        "library": library,
        "study": study,
        "tissue": tissue,
        "donor": donor,
    }
    features = list("abcde") + [f"x{j}" for j in range(16)]
    counts = rng.poisson(3.0, size=(n, len(features)))
    counts[:, 5] += 1
    return counts, features, obs


def data_for(counts=None):
    x, genes, obs = fixture()
    return prepare(Cohort(sparse.csr_matrix(x if counts is None else counts), genes, obs), PANELS)


def holdout(data, scope="study", group="oak"):
    return next(r for r in evaluate(data, CONFIG, scope=scope) if r.held_out == group)


class SeparationTests(unittest.TestCase):
    def test_panel_union_and_signed_means(self):
        counts, _, _ = fixture()
        data = data_for()
        denominator = counts[:, 5:].sum(axis=1)
        normalized = np.log1p(10000.0 * counts / denominator[:, None])
        assert_array_equal(data.technical[:, 0], denominator)
        assert_array_equal(data.technical[:, 1], (counts[:, 5:] > 0).sum(axis=1))
        assert_allclose(data.x.toarray(), normalized[:, 5:], rtol=2e-6)
        a = normalized[:, :2].mean(axis=1) - normalized[:, 2:4].mean(axis=1)
        b = normalized[:, 3:5].mean(axis=1)
        assert_allclose(data.y, np.column_stack((a, b)), atol=1e-12)
        self.assertEqual(data.panels, ("signed", "shared"))
        self.assertEqual(len(data.genes), 16)
        self.assertFalse(set(data.genes) & set("abcde"))

    def test_shared_donors_purged_from_each_training_set(self):
        data = data_for()
        subjects = data.obs["donor"]
        for scope in ("study", "tissue"):
            for fold in folds(data, scope):
                with self.subTest(scope=scope, held=fold.name):
                    test = data.obs[scope] == fold.name
                    blocked = np.isin(subjects, subjects[test])
                    assert_array_equal(fold.test, np.flatnonzero(test))
                    assert_array_equal(fold.train, np.flatnonzero(~blocked))
                    assert_array_equal(fold.embargoed, np.flatnonzero(blocked & ~test))
                    self.assertFalse(set(subjects[fold.train]) & set(subjects[fold.test]))
                    if "shared" in subjects[fold.test]:
                        self.assertEqual(len(fold.embargoed), 6)

    def test_disjoint_rows_with_same_subject_are_not_valid_references(self):
        data = data_for()
        coordinates = np.arange(96.0).reshape(48, 2)
        with self.assertRaises(ValueError):
            readout(data, coordinates, np.arange(24, 36), np.arange(6), CONFIG)

    def test_mutating_query_targets_changes_truth_but_no_predictions(self):
        x, _, _ = fixture()
        first = data_for(x)
        before = holdout(first)
        x[before.query, 0] += 700
        x[before.query, 4] += 500
        second = data_for(x)
        after = holdout(second)
        self.assertFalse(np.allclose(first.y[before.query], second.y[before.query]))
        assert_array_equal(first.technical, second.technical)
        self.assertEqual((first.x != second.x).nnz, 0)
        self.assertEqual(before.model_hash, after.model_hash)
        assert_array_equal(before.neighbors, after.neighbors)
        for method in before.predictions:
            assert_allclose(before.predictions[method], after.predictions[method], atol=1e-12)

    def test_query_covariates_cannot_change_fitted_model_or_other_queries(self):
        for scope, held in (("study", "oak"), ("tissue", "stem")):
            with self.subTest(scope=scope):
                x, _, _ = fixture()
                before = holdout(data_for(x), scope, held)
                x[before.query[0], 5:] = np.arange(1, 17) ** 4
                after = holdout(data_for(x), scope, held)
                self.assertEqual(before.model_hash, after.model_hash)
                assert_array_equal(before.features, after.features)
                assert_array_equal(before.neighbors[1:], after.neighbors[1:])
                for method in before.predictions:
                    assert_allclose(
                        before.predictions[method][1:],
                        after.predictions[method][1:],
                        atol=1e-12,
                    )

    def test_embargoed_rows_cannot_change_training_or_predictions(self):
        x, _, _ = fixture()
        data = data_for(x)
        fold = next(f for f in folds(data) if f.name == "oak")
        before = holdout(data)
        x[fold.embargoed, :] += 350
        after = holdout(data_for(x))
        self.assertEqual(before.model_hash, after.model_hash)
        assert_array_equal(before.neighbors, after.neighbors)
        for method in before.predictions:
            assert_allclose(before.predictions[method], after.predictions[method])

    def test_fit_does_not_depend_on_any_target_values(self):
        data = data_for()
        train = next(folds(data)).train
        a = fit_projection(data, train, CONFIG)
        b = fit_projection(replace(data, y=-17 * data.y), train, CONFIG)
        self.assertEqual(a.fingerprint(), b.fingerprint())
        altered = replace(data, genes=data.genes[::-1].copy())
        with self.assertRaises(ValueError):
            a.transform(altered, train)

    def test_crossed_reference_and_fit_cells(self):
        data = data_for()
        obs = data.obs
        study = list(evaluate(data, CONFIG, scope="study", crossed=True))
        tissue = list(evaluate(data, CONFIG, scope="tissue", crossed=True))
        self.assertEqual(len(study), 8)
        self.assertEqual(len(tissue), 6)
        by_scope = {(r.scope, r.held_out): r for r in study + tissue}
        for name in np.unique(obs["study"]):
            query = np.flatnonzero(obs["study"] == name)
            group = obs["tissue"][query[0]]
            ss = by_scope["study", name]
            st = by_scope["study_fit_other_tissue_ref", name]
            ts = by_scope["tissue_fit_other_study_ref", name]
            tt = by_scope["tissue", group]
            self.assertEqual(ss.model_hash, st.model_hash)
            self.assertEqual(tt.model_hash, ts.model_hash)
            assert_array_equal(ss.reference, ts.reference)
            assert_array_equal(tt.reference, st.reference)
            self.assertNotIn(group, obs["tissue"][tt.train])
            self.assertNotIn(group, obs["tissue"][st.reference])
            self.assertNotIn(name, obs["study"][ts.reference])
            for result in (ss, st, ts, tt):
                q = result.query
                for indices in (result.train, result.reference):
                    self.assertFalse(set(obs["donor"][indices]) & set(obs["donor"][q]))
                self.assertTrue(np.isin(result.neighbors, result.reference).all())
                assert_allclose(result.predictions["knn"], data.y[result.neighbors].mean(1))
            for result in (ss, st, ts):
                assert_array_equal(result.query, query)
            for result in (st, ts):
                self.assertEqual(set(result.predictions), {"knn"})
            for result in (ss, tt):
                self.assertEqual(set(result.predictions), {"knn", "mean", "ridge"})

    def test_reference_ridge_matches_augmented_least_squares(self):
        data = data_for()
        result = holdout(data)
        model = fit_projection(data, result.train, CONFIG)
        z = model.transform(data, np.arange(len(data.y)))
        ref = result.reference
        design = np.column_stack((np.ones(len(z)), z))
        penalty = np.sqrt(CONFIG.ridge) * np.eye(design.shape[1])
        penalty[0, 0] = 0
        b = np.vstack((data.y[ref], np.zeros((len(penalty), data.y.shape[1]))))
        beta = np.linalg.lstsq(np.vstack((design[ref], penalty)), b, rcond=None)[0]
        assert_allclose(result.predictions["ridge"], design[result.query] @ beta, atol=1e-9)
        assert_allclose(result.predictions["mean"][0], data.y[ref].mean(axis=0))

    def test_crossed_analysis_rejects_non_nested_studies(self):
        x, genes, obs = fixture()
        obs["tissue"][:6] = "leaf"
        data = prepare(Cohort(x, genes, obs), PANELS)
        with self.assertRaises(ValueError):
            list(evaluate(data, CONFIG, crossed=True))


class MetricTests(unittest.TestCase):
    def test_ties_and_conditional_ranks_against_least_squares(self):
        a = np.array([1, 1, 3, 4, 7, 1, 4, 3, 8], dtype=float)
        b = np.array([9, 4, 4, 5, 1, 2, 3, 1, 1], dtype=float)
        depth = np.array([7, 3, 8, 9, 8, 4, 4, 5, 3], dtype=float)
        adjust = np.column_stack((depth, depth, np.ones(len(a))))
        rank_pair = rankdata(np.column_stack((a, b)), axis=0)
        design = np.column_stack((np.ones(len(a)), rankdata(depth)))
        resid = rank_pair - design @ np.linalg.lstsq(design, rank_pair, rcond=None)[0]
        assert_allclose(rank_correlation(a, b)[0], spearmanr(a, b).statistic)
        expected = np.corrcoef(resid.T)[0, 1]
        assert_allclose(rank_correlation(a, b, adjust)[0], expected, atol=1e-12)
        assert_allclose(rank_correlation(a, b, depth)[0], expected, atol=1e-12)

    def test_unidentified_rank_is_missing(self):
        v = np.arange(10.0)
        self.assertTrue(np.isnan(rank_correlation(v, np.ones_like(v))[0]))
        self.assertTrue(np.isnan(rank_correlation(v, v[::-1], adjust=v)[0]))
        self.assertTrue(np.isnan(rank_correlation(v[:2], v[:2])[0]))
        self.assertTrue(np.isnan(rank_correlation(v[:3], v[:3], adjust=v[:3])[0]))

    def test_library_metrics_follow_query_order(self):
        data = data_for()
        q = np.array([6, 0, 5, 7, 10, 9, 1, 2, 8, 11, 4, 3])
        pred = data.y[q] * 2.5 + 1.0
        rows = score_libraries(data, q, pred, "linear")
        self.assertEqual(len(rows), 4)
        for row in rows:
            col = data.panels.index(row["panel"])
            subset = data.obs["library"][q] == row["library"]
            y = data.y[q[subset], col]
            self.assertEqual(row["n"], 6)
            self.assertAlmostEqual(row["rho"], 1.0)
            self.assertAlmostEqual(row["mae"], np.abs(1.5 * y + 1).mean())
            self.assertAlmostEqual(row["predicted"], pred[subset, col].mean())
            self.assertAlmostEqual(row["observed"], y.mean())

    def test_pair_means_and_incomplete_donors(self):
        values = [1, 2, 4, 9, 7, 5, 8]
        units = ["x", "x", "x", "y", "y", "z", "z"]
        region = ["left", "right", "right", "left", "right", "left", "other"]
        complete, delta, excluded = paired_contrasts(values, units, region, "right", "left")
        self.assertEqual(list(complete), ["x", "y"])
        self.assertEqual(list(excluded), ["z"])
        assert_allclose(delta, [[2.0], [-2.0]])

    def test_skill_direction_and_zero_denominator(self):
        result = contrast_metrics([2, -1, 0], [0, 1, 3])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["n_direction"], 2)
        self.assertAlmostEqual(result["direction"], 0.25)
        self.assertAlmostEqual(result["skill"], 1 - 7 / 3)
        self.assertAlmostEqual(result["amplitude"], 4 / 3)
        self.assertAlmostEqual(result["slope"], -1 / 5)
        zero = contrast_metrics([0, 0], [4, 2])
        self.assertEqual(zero["mae"], 3)
        for key in ("skill", "amplitude", "slope", "direction"):
            self.assertTrue(np.isnan(zero[key]))

    def test_factor_interactions_split_equally(self):
        corners = {
            (a, b, c): np.array([2 * a - b + 4 * a * b + 6 * a * b * c, 3 * c])
            for a, b, c in itertools.product((0, 1), repeat=3)
        }
        effects = factorial_effects(corners)
        assert_allclose(effects, [[6, 0], [3, 0], [2, 3]])
        assert_allclose(effects.sum(axis=0), corners[1, 1, 1] - corners[0, 0, 0])


class ValidationTests(unittest.TestCase):
    def test_invalid_observation_identifiers(self):
        for key, value in (
            ("cell", "cell1"),
            ("study", ""),
            ("donor", "untrimmed "),
            ("library", "lane1"),
            ("tissue", None),
        ):
            x, genes, obs = fixture()
            obs[key] = list(obs[key])
            obs[key][0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                Cohort(x, genes, obs)

    def test_key_and_matrix_misalignment(self):
        x, genes, obs = fixture()
        with self.assertRaises(ValueError):
            Cohort(x.T, genes, obs)
        with self.assertRaises(ValueError):
            Cohort(x, genes[:-1] + genes[:1], obs)
        for value in (-1, np.nan, 0.5, np.inf):
            bad = x.astype(float)
            bad[0, 0] = value
            with self.subTest(count=value), self.assertRaises(ValueError):
                Cohort(bad, genes, obs)

    def test_no_reference_after_purge(self):
        x, genes, obs = fixture()
        obs["donor"] = ["one"] * len(x)
        data = prepare(Cohort(x, genes, obs), PANELS)
        with self.assertRaises(ValueError):
            list(folds(data))

    def test_invalid_panel_and_zero_library(self):
        x, genes, obs = fixture()
        cohort = Cohort(x, genes, obs)
        for panels in ({}, {"u": {}}, {"u": {"a": 1, "b": -1}}, {"u": {"a": 2}}):
            with self.subTest(panel=panels), self.assertRaises(ValueError):
                prepare(cohort, panels)
        x[0, 5:] = 0
        with self.assertRaises(ValueError):
            prepare(Cohort(x, genes, obs), PANELS)

    def test_bad_query_indices_and_wrong_prediction_shapes(self):
        data = data_for()
        for q in ([-1], [0, 0], [48], [0.5]):
            with self.subTest(indices=q), self.assertRaises(ValueError):
                score_libraries(data, q, np.zeros((len(q), 2)), "model")
        with self.assertRaises(ValueError):
            score_libraries(data, [0, 1], np.zeros((2, 1)), "model")

    def test_bad_adjustment_length_even_for_small_groups(self):
        for n in (2, 5):
            with self.subTest(size=n), self.assertRaises(ValueError):
                rank_correlation(np.arange(n), np.arange(n), adjust=[1])

    def test_missing_or_misspelled_region_and_donor(self):
        for donor, pos, neg in (
            (["", ""], "left", "right"),
            (["u", "u"], "lef", "right"),
            (["u", "u"], "left", "left"),
            (["u", "u"], "left", "rigt"),
        ):
            with self.subTest(donor=donor, pos=pos, neg=neg), self.assertRaises(ValueError):
                paired_contrasts([1, 3], donor, ["left", "right"], pos, neg)

    def test_boundary_ties_are_stable_under_reference_permutation(self):
        z = np.zeros((10, 2))
        z[9] = 100.0
        orders = ([9, 5, 1, 3, 4, 2], [2, 5, 1, 4, 3, 9])
        for order in orders:
            for block in (1, 12):
                neighbors = nearest(z, order, [8, 0], k=3, block=block)
                assert_array_equal(neighbors, [[1, 2, 3], [1, 2, 3]])

    def test_invalid_neighbors_and_fold_names(self):
        z = np.zeros((10, 2))
        for ref, q, k in [([1, 1], [0], 1), ([0, 1], [1], 1), ([1], [0], 2)]:
            with self.subTest(ref=ref, q=q, k=k), self.assertRaises(ValueError):
                nearest(z, ref, q, k)
        with self.assertRaises(ValueError):
            list(folds(data_for(), by="phenotype"))
        with self.assertRaises(ValueError):
            list(evaluate(data_for(), CONFIG, threads=0))

    def test_constant_expression_does_not_inflate_feature_eligibility(self):
        x, genes, obs = fixture()
        x = np.ones((24, 16), dtype=int)
        x[:, 0] = np.arange(len(x))
        x[:12, 3:5] = [1, 3]
        x[12:, 3:5] = [3, 1]
        meta = {key: value[: len(x)] for key, value in obs.items()}
        cohort = Cohort(x, genes[:16], meta)
        data = prepare(cohort, {"panel": {"a": 1}}, min_arm=1)
        spread = np.ptp(data.x.toarray(), axis=0)
        self.assertEqual(np.count_nonzero(spread), 2)
        cfg = Config(features=5, dimensions=1, neighbors=2)
        with self.assertRaises(ValueError):
            fit_projection(data, np.arange(len(x)), cfg)

    def test_zero_dimensional_coordinates_have_no_neighbors(self):
        with self.assertRaises(ValueError):
            nearest(np.empty((5, 0)), [1, 2, 3], [0], k=2)

    def test_empty_requested_region_cannot_match_missing_data(self):
        for pos, neg in (("", "right"), ("right", "")):
            with self.subTest(pos=pos, neg=neg), self.assertRaises(ValueError):
                paired_contrasts([1, 2], ["u", "u"], ["", "right"], pos, neg)

    def test_invalid_factor_grid_and_scores(self):
        with self.assertRaises(ValueError):
            factorial_effects({(0, 0): 1, (1, 0): 2, (1, 1): 3})
        with self.assertRaises(ValueError):
            factorial_effects({(0,): [1], (1,): [2, 3]})
        with self.assertRaises(ValueError):
            contrast_metrics([1, 2], [1])
        with self.assertRaises(ValueError):
            rank_correlation([1, np.nan, 3], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
