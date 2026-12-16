"""python -m unittest discover -s tests -p test_sift_descriptor.py"""

import unittest

import numpy as np

from src.sift_descriptor import (
    cell_histograms, describe_sift, dominant_orientation, sample_window,
)


class DescriptorTests(unittest.TestCase):
    def test_circular_magnitude_voting(self):
        # 가장 많은 표본이 아니라 기울기 크기 합이 가장 큰 방향을 고른다.
        theta, hist = dominant_orientation(np.array([2., 3., 1., 1., 1.]),
                                           np.deg2rad([359, 1, 90, 90, 90]))
        self.assertEqual(hist.shape, (36,))
        self.assertEqual(hist[0], 5)
        self.assertEqual(hist[9], 3)
        self.assertEqual(theta, 0)

    def test_cell_order_and_bins(self):
        weights = np.arange(1, 257).reshape(16, 16)
        angles = np.deg2rad((np.arange(256).reshape(16, 16) % 8) * 45)
        expected = np.zeros((4, 4, 8))
        for y, x in np.ndindex(16, 16):
            expected[y // 4, x // 4, x % 8] += weights[y, x]
        np.testing.assert_array_equal(cell_histograms(weights, angles), expected)

    def test_gaussian_votes_only_after_alignment(self):
        axis = np.arange(16) - 7.5
        expected = np.zeros((4, 4, 8))
        for y, x in np.ndindex(16, 16):
            expected[y//4, x//4, 0] += np.exp(-(axis[x]**2 + axis[y]**2) / 128)
        hist = cell_histograms(np.ones((16, 16)), np.zeros((16, 16)), gaussian_weighting=True)
        np.testing.assert_allclose(hist, expected)
        img = np.random.default_rng(1).random((80, 80))
        a, b = {}, {}
        xy = [[0, 0], [24, 25], [35, 39]]
        _, d0 = describe_sift(img, xy, stages=a)
        _, d1 = describe_sift(img, xy, stages=b, gaussian_weighting=True)
        for key in ("indices", "angles_rad", "hist36"):
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["skipped"], b["skipped"])
        self.assertFalse(np.allclose(d0, d1))
        np.testing.assert_allclose(np.linalg.norm(d1, axis=1), 1)

    def test_trilinear_eight_votes_and_circular_seam(self):
        magnitude = np.zeros((16, 16))
        magnitude[6, 7] = 1
        angles = np.full((16, 16), np.deg2rad(337.5))
        hist = cell_histograms(magnitude, angles, trilinear=True)
        expected = np.zeros_like(hist)
        # Cell centers in sample indices are 1.5, 5.5, 9.5, 13.5.
        for k in (7, 0):
            expected[1:3, 1:3, k] = .5 * np.outer([.875, .125], [.625, .375])
        np.testing.assert_allclose(hist, expected, atol=1e-13)
        self.assertAlmostEqual(hist.sum(), 1)
        weighted = cell_histograms(magnitude, angles, gaussian_weighting=True, trilinear=True)
        np.testing.assert_allclose(weighted, expected * np.exp(-2.5 / 128), atol=1e-13)

    def test_trilinear_outer_grid_and_orientation_periodicity(self):
        magnitude = np.zeros((16, 16))
        magnitude[0, 0] = 1
        for theta in [0., 2 * np.pi, -2 * np.pi]:
            hist = cell_histograms(magnitude, np.full((16, 16), theta), trilinear=True)
            self.assertAlmostEqual(hist[0, 0, 0], .625 ** 2)
            self.assertAlmostEqual(hist.sum(), .625 ** 2)

    def test_trilinear_keeps_dominant_orientation_and_normalizes(self):
        image = np.random.default_rng(3).random((90, 90))
        points = [[0, 0], [30, 32], [60, 59]]
        a, b = {}, {}
        xy, old = describe_sift(image, points, gaussian_weighting=True, stages=a)
        xy2, new = describe_sift(image, points, gaussian_weighting=True, trilinear=True, stages=b)
        np.testing.assert_array_equal(xy, xy2)
        np.testing.assert_array_equal(a["hist36"], b["hist36"])
        np.testing.assert_array_equal(a["angles_rad"], b["angles_rad"])
        self.assertEqual(new.shape, (2, 128))
        self.assertFalse(np.allclose(old, new))
        np.testing.assert_allclose(np.linalg.norm(new, axis=1), 1)

    def test_clipping_order_and_unchanged_detection(self):
        img = np.random.default_rng(15).random((95, 110))
        points = [[40, 38], [72, 64], [1, 2]]
        for use_weights, interpolate in [(True, True), (False, False), (False, True)]:
            options = dict(gaussian_weighting=use_weights, trilinear=interpolate)
            d0, d1 = {}, {}
            x0, before = describe_sift(img, points, **options, stages=d0)
            x1, after = describe_sift(img, points, **options, clipping=True, stages=d1)
            np.testing.assert_array_equal(x0, x1)
            for key in ["indices", "cells", "angles_rad", "hist36"]:
                np.testing.assert_array_equal(d0[key], d1[key])
            self.assertTrue(np.any(before > .2))
            expected = np.minimum(before, .2)
            expected /= np.linalg.norm(expected, axis=1, keepdims=True)
            np.testing.assert_allclose(after, expected, atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(after, axis=1), 1)
            self.assertTrue(np.any(after > .2))

    def test_clipping_flat_patch(self):
        xy, desc = describe_sift(np.zeros((48, 48)), [[24, 24]], clipping=True)
        self.assertEqual(xy.shape, (0, 2))
        self.assertEqual(desc.shape, (0, 128))

    def test_sampling_location_and_direction(self):
        # 아래로 증가하는 기울기 벡터. 창을 90도 돌리면 첫 표본은 (23.5, 8.5).
        iy = np.indices((33, 33), dtype=float)[1]
        mag, direction = sample_window(np.zeros_like(iy), iy, (16, 16), np.pi / 2)
        self.assertAlmostEqual(mag[0, 0], 23.5)
        self.assertAlmostEqual(mag[0, -1], 23.5)
        self.assertAlmostEqual(mag[-1, 0], 8.5)
        np.testing.assert_allclose(direction, 0)

    def test_linear_ramp_and_level_input(self):
        ramp = np.indices((65, 65), dtype=float)[0] / 64
        st = {}
        xy, d = describe_sift(ramp, [[32, 32]], sigma=None, spacing=2, stages=st)
        self.assertEqual(st["hist36"][0].argmax(), 9)
        np.testing.assert_allclose(st["angles_rad"], [np.pi / 2])
        expected = np.zeros((1, 128))
        expected[:, ::8] = .25
        np.testing.assert_allclose(d, expected)

    def test_index_mapping_and_normalization(self):
        img = np.random.default_rng(42).integers(0, 256, (80, 90), dtype=np.uint8)
        points = np.array([[0, 0], [21, 33], [89, 79], [51.5, 55.5]])
        st = {}
        xy, d = describe_sift(img, points, stages=st)
        np.testing.assert_array_equal(st["indices"], [1, 3])
        np.testing.assert_array_equal(xy, points[[1, 3]])
        self.assertEqual(st["skipped"]["border"], 2)
        self.assertEqual(d.shape, (2, 128))
        np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1, atol=1e-12)
        self.assertTrue(np.all(d >= 0))
        # 같은 국소 구조와 좌표를 90도 회전해 정렬 부호와 셀 순서를 검증한다.
        rotated_xy = np.column_stack((xy[:, 1], img.shape[1] - 1 - xy[:, 0]))
        _, rotated = describe_sift(np.rot90(img), rotated_xy)
        np.testing.assert_allclose(d, rotated, atol=1e-12)

    def test_no_valid_point(self):
        for points in ([], [[0, 2]], [[24, 24]]):
            st = {}
            xy, d = describe_sift(np.full((48, 48), 127, np.uint8), points, stages=st)
            self.assertEqual(xy.shape, (0, 2))
            self.assertEqual(d.shape, (0, 128))
            self.assertEqual(st["cells"].shape, (0, 4, 4, 8))
            self.assertEqual(sum(st["skipped"].values()), len(points))

    def test_rotated_border(self):
        y, x = np.indices((40, 40))
        # 8 px 여백은 수평 창에는 충분하나 대각선으로 돌린 창에는 부족하다.
        st = {}
        xy, _ = describe_sift((x + y) / 80, [[8, 8], [20, 20]], stages=st)
        np.testing.assert_array_equal(xy, [[20, 20]])
        self.assertEqual(st["skipped"]["border"], 1)


if __name__ == "__main__":
    unittest.main()
