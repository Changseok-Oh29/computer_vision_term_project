"""python -m unittest discover -s tests -p test_matching.py"""

import unittest

import numpy as np

from src.matching import match_descriptors


class MatchingTests(unittest.TestCase):
    def test_against_direct_l2(self):
        rng = np.random.default_rng(17)
        a, b = rng.random((273, 128)), rng.random((23, 128))
        a[::3] = b[7]
        st = {}
        matches = match_descriptors(a, b, stages=st)
        dist = np.linalg.norm(a[:, None] - b[None, :], axis=2)
        first_two = np.argsort(dist, axis=1)[:, :2]
        expected = np.take_along_axis(dist, first_two, axis=1)
        np.testing.assert_array_equal(st["neighbors"], first_two)
        np.testing.assert_allclose(st["distances"], expected)
        keep = expected[:, 0] / expected[:, 1] < .75
        np.testing.assert_array_equal(matches, np.column_stack((np.flatnonzero(keep), first_two[keep, 0])))

    def test_strict_threshold_and_unsquared_distance(self):
        # 3/4와 4/5는 모두 탈락하고 1/4만 통과해야 한다.
        for d1, d2, count in [(3, 4, 0), (4, 5, 0), (1, 4, 1)]:
            pairs = match_descriptors([[0]], [[d2], [d1]])
            self.assertEqual(pairs.shape, (count, 2))

    def test_ambiguous_and_exact(self):
        self.assertEqual(len(match_descriptors([[0]], [[0], [0]])), 0)
        self.assertEqual(len(match_descriptors([[0]], [[1], [-1]])), 0)
        np.testing.assert_array_equal(match_descriptors([[0]], [[1], [0]]), [[0, 1]])

    def test_insufficient_candidates_and_off(self):
        empty = np.empty((0, 2))
        one = np.array([[1, 0]])
        for a, b in [(empty, one), (one, empty), (one, one)]:
            pairs = match_descriptors(a, b)
            self.assertEqual(pairs.shape, (0, 2))
            self.assertTrue(np.issubdtype(pairs.dtype, np.integer))
        self.assertEqual(match_descriptors(one, empty, ratio=None).shape, (0, 2))
        np.testing.assert_array_equal(match_descriptors(one, one, ratio=None), [[0, 0]])

    def test_one_way_indices(self):
        pairs = match_descriptors([[4], [1], [0]], [[8], [0]])
        np.testing.assert_array_equal(pairs, [[1, 1], [2, 1]])

    def test_bad_input(self):
        for a, b in [([[0]], [[1, 2]]), ([[np.nan]], [[1]])]:
            with self.assertRaises(ValueError):
                match_descriptors(a, b)
        with self.assertRaises(ValueError):
            match_descriptors([[1]], [[0]], ratio=0)


if __name__ == "__main__":
    unittest.main()
