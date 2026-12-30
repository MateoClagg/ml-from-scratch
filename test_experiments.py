import unittest
import numpy as np
from experiments.pose import angular_error, synthetic, evaluate
from experiments.studies import regression, reviews, context


class Experiments(unittest.TestCase):
    def test_boundary(self):
        pred = np.radians([359, 1, 0])
        actual = np.radians([1, 359, 180])
        np.testing.assert_allclose(np.degrees(angular_error(pred, actual)), [2, 2, 180])

    def test_pose(self):
        self.assertLess(evaluate(*synthetic())["circular_mae"], 2)

    def test_regression(self):
        r = regression()
        self.assertAlmostEqual(r["gd"], r["lstsq"], places=3)
        self.assertLess(r["half_mse"][-1], r["half_mse"][0])

    def test_text(self):
        self.assertLess(context(), 1e-10)
        scores = reviews()
        for mode in ("binary", "count", "tfidf"):
            self.assertEqual(scores[mode], [1.0]*5)
        np.testing.assert_allclose(scores["original_idf"], [.625, 1, .875, .625, 1])
