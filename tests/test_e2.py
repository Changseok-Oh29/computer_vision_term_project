"""Check E2 statistics independently of the photographed scene."""
import unittest
from types import SimpleNamespace

import numpy as np

from experiments.e2 import required_iterations, summarize, removed_at_06, RATIOS
from src.pipeline import match_pair


class TestRatioExperiment(unittest.TestCase):
    def test_estimated_draws(self):
        for count, expected in [(20, 2876), (30, 567), (50, 72), (80, 9), (100, 1)]:
            self.assertEqual(required_iterations(count, 100), expected)
            q = 1 - (count / 100)**4
            self.assertLessEqual(q**expected, .01)
            self.assertGreater(q**(expected-1), .01)

    def test_insufficient_support(self):
        self.assertIsNone(required_iterations(3, 10))
        self.assertIsNone(required_iterations(0, 0))
        with self.assertRaises(ValueError):
            required_iterations(11, 10)

    def test_pooling(self):
        rows = [dict(ratio="0.6", matches=10, inliers=5, n99=72),
                dict(ratio="0.6", matches=90, inliers=90, n99=1)]
        row, = summarize(rows)
        self.assertEqual(row["inlier_ratio"], .95)
        self.assertEqual(row["mean_n99"], 36.5)
        self.assertEqual(row["outliers"], 5)

    def test_strict_thresholds_and_off(self):
        def features(x):
            return SimpleNamespace(descriptors=np.array(x)[:, None], xy=np.zeros((len(x), 2)))
        a, b = features([0, 3, 4, 5]), features([0, 8])
        self.assertEqual([len(match_pair(a, b, t).matches) for t in RATIOS], [4, 1, 3, 3])

    def test_removed_matches_use_base_model(self):
        base = SimpleNamespace(matches=np.array([[1, 0], [2, 0], [4, 1], [7, 4]]),
                               inliers=np.array([True, False, True, True]))
        strict = SimpleNamespace(matches=base.matches[[2, 3]], inliers=np.array([False, True]))
        row = removed_at_06("test", strict, base)
        self.assertEqual(row["removed"], 2)
        self.assertEqual(row["inliers_at_075_removed"], 1)
        self.assertEqual(row["outliers_at_075_removed"], 1)
        self.assertEqual(row["inliers_at_075_kept"], 2)
        self.assertEqual(row["inliers_at_06"], 1)
