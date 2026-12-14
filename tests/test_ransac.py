"""python -m unittest discover -s tests -p test_ransac.py"""

import unittest
from unittest.mock import patch

import numpy as np

from src.homography import compute_homography, project_points, reprojection_error
from src.ransac import ransac_homography


class RansacTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.src = rng.uniform([0, 0], [1280, 720], size=(60, 2))
        H = np.array([[1.03, .05, -130], [-.01, .94, 20], [.0002, -.0001, 1.]])
        self.dst = project_points(self.src, H)
        self.dst += rng.normal(0, 0.15, self.dst.shape)
        self.dst[45:] += [120, -90]

    def test_four_options_and_known_outliers(self):
        cases = [
            dict(normalize=False, refit=False),
            dict(normalize=False, refit=True),
            dict(normalize=True, refit=False),
            dict(normalize=True, refit=True),
        ]
        for options in cases:
            with self.subTest(**options):
                st = {}
                H, mask = ransac_homography(self.src, self.dst, iterations=40, stages=st, **options)
                np.testing.assert_array_equal(mask, np.arange(60) < 45)
                sample = st["best_sample"]
                self.assertEqual(len(np.unique(sample)), 4)
                norm = options["normalize"]
                minimal = compute_homography(self.src[sample], self.dst[sample], normalize=norm)
                np.testing.assert_allclose(st["best_H"], minimal, rtol=0, atol=1e-10)
                rows = st["best_inliers"] if options["refit"] else sample
                expected = compute_homography(self.src[rows], self.dst[rows], normalize=norm)
                np.testing.assert_allclose(H, expected, rtol=0, atol=1e-10)

    def test_refit_rescores_once_and_preserves_original_mask(self):
        st = {}
        H, mask = ransac_homography(self.src, self.dst, iterations=20, threshold=.35,
                                    seed=0, stages=st)
        before = reprojection_error(self.src, self.dst, st["best_H"]) < .35
        np.testing.assert_array_equal(st["best_inliers"], before)
        np.testing.assert_array_equal(mask, reprojection_error(self.src, self.dst, H) < .35)
        self.assertTrue(np.any(mask != before))
        np.testing.assert_allclose(H, compute_homography(self.src[before], self.dst[before]))

    def test_same_seed_same_model_before_refit(self):
        a, b = {}, {}
        H, mask = ransac_homography(self.src, self.dst, iterations=20, refit=False, stages=a)
        ransac_homography(self.src, self.dst, iterations=20, seed=42, stages=b)
        np.testing.assert_array_equal(a["best_sample"], b["best_sample"])
        np.testing.assert_array_equal(mask, b["best_inliers"])
        np.testing.assert_allclose(H, b["best_H"])
        self.assertEqual(a["iterations"], 20)
        self.assertTrue(1 <= a["best_iteration"] <= 20)

    def test_threshold_is_strict_and_ties_use_mean_error(self):
        src = self.src[:5]
        st = {}
        # 오차를 고정해 부동소수점 반올림과 무관하게 경계와 동점을 검사한다.
        errors = [np.array([1., 1., 1., 1., 3.]), np.array([0., 0., 0., 1., 3.])]
        with patch("src.ransac.reprojection_error", side_effect=errors):
            _, mask = ransac_homography(src, src, iterations=2, refit=False, stages=st)
        self.assertEqual(st["best_iteration"], 2)
        np.testing.assert_array_equal(mask, [True, True, True, True, False])

    def test_skips_duplicate_destination_and_counts_attempts(self):
        src = self.src[:5]
        dst = src.copy()
        dst[4] = dst[0]
        st = {}
        H, mask = ransac_homography(src, dst, iterations=20, stages=st)
        self.assertTrue(0 < st["valid_samples"] < st["iterations"])
        self.assertEqual(mask.sum(), 4)
        self.assertEqual(H.shape, (3, 3))

    def test_all_samples_degenerate(self):
        line = np.column_stack((np.arange(8), np.arange(8)))
        with self.assertRaisesRegex(ValueError, "no valid"):
            ransac_homography(line, line, iterations=5)

    def test_invalid_inputs(self):
        for args in (dict(iterations=0), dict(iterations=2.5), dict(threshold=0),
                     dict(threshold=np.nan), dict(refit="False"), dict(normalize=1)):
            with self.assertRaises(ValueError):
                ransac_homography(self.src, self.dst, **args)
        for src, dst in [(self.src[:3], self.dst[:3]), (self.src[:4], self.dst),
                         (self.src[:, 0], self.dst), (self.src, np.full_like(self.dst, np.inf))]:
            with self.assertRaises(ValueError):
                ransac_homography(src, dst)


if __name__ == "__main__":
    unittest.main()
