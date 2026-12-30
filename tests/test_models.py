import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scratchml import (DecisionTree, LDA, LinearRegression, LogisticRegression,
                       MultinomialNB, PCA, RandomForest, Vectorizer, softmax,
                       stratified_split)
from scratchml.trees import entropy


class LinearTests(unittest.TestCase):
    def test_singular_design(self):
        x = np.array([[1, 2], [2, 4], [3, 6]])
        assert_allclose(LinearRegression().fit(x, [3, 5, 7]).predict(x), [3, 5, 7])

    def test_gradient_matches_least_squares(self):
        x = np.arange(-4, 5)[:, None]
        y = x[:, 0] * 3.5 - 2
        gd = LinearRegression("gd").fit(x, y)
        self.assertLess(gd.losses_[-1], gd.losses_[0])
        assert_allclose(gd.predict(x), LinearRegression().fit(x, y).predict(x))

    def test_extreme_logits(self):
        assert_allclose(softmax([[10000, 10000], [-5000, 5000]]), [[.5, .5], [0, 1]])

    def test_multiclass(self):
        x, y = np.eye(3), ["oak", "pine", "ash"]
        model = LogisticRegression().fit(x, y)
        assert_array_equal(model.predict(x), y)
        assert_allclose(model.predict_proba(x).sum(axis=1), 1)

    def test_binary(self):
        model = LogisticRegression().fit([[-1], [1]], [-5, 21])
        assert_array_equal(model.predict([[-2], [2]]), [-5, 21])

    def test_bad_shapes(self):
        with self.assertRaises(ValueError):
            LinearRegression().fit([[1], [2]], [[0], [1]])


class ProjectionTests(unittest.TestCase):
    def test_center_and_reconstruct(self):
        x = np.array([[1, 3], [2, 5], [3, 7]])
        p = PCA().fit(x)
        self.assertEqual(p.basis_.shape, (2, 1))
        assert_allclose(p.inverse_transform(p.transform([[4, 9]])), [[4, 9]])

    def test_constant_pca(self):
        with self.assertRaises(ValueError):
            PCA().fit(np.ones((5, 3)))

    def test_singular_within_class(self):
        x = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
        z = LDA().fit(x, ["a", "a", "b", "b"]).transform(x)
        self.assertEqual(z.shape, (4, 1))
        self.assertGreater(abs(z[0, 0] - z[-1, 0]), 1)

    def test_split_is_disjoint(self):
        y = np.repeat([1, 2, 3], [10, 15, 20])
        tr, te = stratified_split(y)
        assert_array_equal(np.sort(np.r_[tr, te]), np.arange(len(y)))
        assert_array_equal(np.unique(y[te], return_counts=True)[1], [2, 3, 4])


class TreeTests(unittest.TestCase):
    def test_entropy_in_bits(self):
        assert_allclose(entropy([[5, 5], [0, 2]]), [1, 0])

    def test_constant_features(self):
        tree = DecisionTree().fit([[1], [1], [1]], ["a", "b", "a"])
        self.assertEqual(tree.predict([[1]])[0], "a")

    def test_threshold(self):
        model = DecisionTree(depth=1).fit([[1], [1], [3], [4]], [0, 0, 9, 9])
        assert_array_equal(model.predict([[2], [2.1]]), [0, 9])

    def test_reproducible_forest(self):
        x = np.arange(40)[:, None]
        y = np.where(x.ravel() < 20, "left", "right")
        a, b = (RandomForest().fit(x, y) for _ in range(2))
        assert_array_equal(a.predict(x), b.predict(x))
        assert_array_equal(a.predict([[0], [39]]), ["left", "right"])


class TextTests(unittest.TestCase):
    def test_counts(self):
        for mode, expected in [("binary", 1), ("count", 2)]:
            v = Vectorizer(mode).fit(["ski ski"])
            assert_array_equal(v.transform(["Ski, ski!", "unknown"]), [[expected], [0]])

    def test_tfidf(self):
        v = Vectorizer("tfidf").fit(["snow", "snow ski"])
        assert_allclose(v.transform(["ski snow", ""]), [[(1+np.log(1.5))/2, .5], [0, 0]])

    def test_smoothing_and_prior(self):
        model = MultinomialNB().fit([[0, 2], [0, 3], [5, 0]], ["a", "a", "b"])
        assert_array_equal(model.predict([[0, 0], [3, 0]]), ["a", "b"])
        assert_allclose(np.exp(model.log_prob_).sum(axis=1), 1)

    def test_negative_counts(self):
        with self.assertRaises(ValueError):
            MultinomialNB().fit([[-1], [2]], [1, 2])
