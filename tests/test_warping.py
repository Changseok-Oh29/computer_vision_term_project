"""python -m unittest discover -s tests -p test_warping.py"""

import unittest

import numpy as np

from src.chaining import chain_homographies, compute_canvas
from src.warping import forward_warp, inverse_warp, sample_bilinear, sample_nearest, warp_image


def shift(dx, dy):
    return np.array([[1., 0., dx], [0., 1., dy], [0., 0., 1.]])


MODES = [(d, m) for d in ("forward", "inverse") for m in ("nearest", "bilinear")]


class WarpingTests(unittest.TestCase):
    def test_identity_black_and_last_pixel(self):
        gray = np.array([[0, 20, 90], [40, 60, 255]], np.uint8)
        for src in (gray, np.stack([gray, gray // 2, gray // 3], axis=2)):
            for d, m in MODES:
                with self.subTest(shape=src.shape, direction=d, method=m):
                    out, valid = warp_image(src, np.eye(3), (2, 3), d, m)
                    self.assertEqual(out.dtype, src.dtype)
                    self.assertEqual(valid.dtype, np.bool_)
                    np.testing.assert_array_equal(out, src)
                    np.testing.assert_array_equal(valid, np.ones((2, 3), bool))

    def test_canvas_from_chaining(self):
        a = np.array([[0, 22], [55, 77]], np.uint8)
        G = chain_homographies([shift(-1, -1)], reference_index=1)
        c = compute_canvas([a.shape, a.shape], G)
        for i in (0, 1):
            expected = np.zeros((3, 3), np.uint8)
            expected[i:i+2, i:i+2] = a
            mask = np.zeros((3, 3), bool)
            mask[i:i+2, i:i+2] = True
            for d, m in MODES:
                out, valid = warp_image(a, c.homographies[i], (c.height, c.width), d, m)
                np.testing.assert_array_equal(out, expected)
                np.testing.assert_array_equal(valid, mask)

    def test_crop_and_outside(self):
        src = np.arange(6).reshape(2, 3)
        for d, m in MODES:
            out, valid = warp_image(src, shift(-1, 1), (2, 3), d, m)
            np.testing.assert_array_equal(out, [[0, 0, 0], [1, 2, 0]])
            np.testing.assert_array_equal(valid, [[0, 0, 0], [1, 1, 0]])
            out, valid = warp_image(src, shift(15, -6), (2, 3), d, m)
            self.assertFalse(valid.any())
            self.assertFalse(out.any())

    def test_enlarge_forward_leaves_unassigned_pixels(self):
        src = np.array([[0., 10.], [20., 30.]])
        scale = np.diag([2., 2., 1.])
        for m in ("nearest", "bilinear"):
            out, valid = forward_warp(src, scale, (3, 3), m)
            np.testing.assert_array_equal(valid, [[1, 0, 1], [0, 0, 0], [1, 0, 1]])
            np.testing.assert_array_equal(out[::2, ::2], src)
            self.assertTrue(np.all(out[~valid] == 0))

    def test_enlarge_inverse_nearest_and_default_bilinear(self):
        src = np.array([[0., 10.], [20., 30.]])
        scale = np.diag([2., 2., 1.])
        out, valid = warp_image(src, scale, (3, 3))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(out, [[0, 5, 10], [10, 15, 20], [20, 25, 30]])
        near, mask = inverse_warp(src, scale, (3, 3), "nearest")
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(near, [[0, 10, 10], [20, 30, 30], [20, 30, 30]])

    def test_bilinear_hand_calculation(self):
        src = np.array([[100, 150], [200, 250]], np.uint8)
        self.assertAlmostEqual(float(sample_bilinear(src, .2, .7)), 180.)
        self.assertEqual(sample_nearest(src, .2, .7), 200)
        out, valid = inverse_warp(src, shift(-.2, -.7), (2, 2))
        self.assertEqual(out[0, 0], 180)
        np.testing.assert_array_equal(valid, [[1, 0], [0, 0]])

    def test_nearest_collision_mean_no_overflow(self):
        src = np.array([[[200, 10, 0], [240, 0, 40], [250, 50, 20]]], np.uint8)
        out, mask = forward_warp(src, np.diag([.4, 1., 1.]), (1, 2), "nearest")
        np.testing.assert_array_equal(out, [[[220, 5, 20], [250, 50, 20]]])
        self.assertTrue(mask.all())

    def test_fractional_splat_colors_and_normalization(self):
        # x로 0.25, y로 0.5 이동. 중앙은 네 픽셀의 가중합, 모서리는 한 점만 기여한다.
        src = np.array([[0., 4.], [8., 12.]])
        out, valid = forward_warp(src, shift(.25, .5), (3, 3), "bilinear")
        self.assertTrue(valid.all())
        np.testing.assert_allclose(out, [[0, 3, 4], [4, 7, 8], [8, 11, 12]])
        out, valid = forward_warp(src, shift(-.25, -.5), (1, 1), "bilinear")
        self.assertTrue(valid[0, 0])
        self.assertAlmostEqual(out[0, 0], 5.)

    def test_single_pixel_and_rgb_fractional(self):
        src = np.array([[[0., 1., 2.]]], np.float32)
        for d, m in MODES:
            out, valid = warp_image(src, shift(1, 0), (1, 2), d, m)
            np.testing.assert_array_equal(valid, [[False, True]])
            np.testing.assert_array_equal(out[:, 1:], src)
        out, valid = forward_warp(src, shift(.1, .4), (2, 2))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(out, np.broadcast_to(src, (2, 2, 3)))

    def test_perspective_and_homogeneous_scale(self):
        # x' = 2x/(1+x/2), y' = 2y/(1+x/2). (2,2)는 고정되고 (1,1)의 원본은 (2/3,2/3).
        H = np.array([[2., 0., 0.], [0., 2., 0.], [.5, 0., 1.]])
        src = np.arange(9, dtype=float).reshape(3, 3)
        for scale in (1., -1e-20, 1e20):
            out, valid = inverse_warp(src, scale * H, (5, 3))
            self.assertAlmostEqual(out[1, 1], 8/3)
            self.assertFalse(valid[4, 2])
            for d, m in MODES:
                out, valid = warp_image(src, scale * H, (5, 3), d, m)
                self.assertTrue(valid[2, 2])
                self.assertTrue(valid[4, 0])
                self.assertEqual(out[4, 0], 6)

    def test_multiple_tiles(self):
        src = np.arange(260*257, dtype=np.float32).reshape(260, 257)
        for d, m in MODES:
            out, mask = warp_image(src, np.eye(3), src.shape, d, m)
            self.assertTrue(mask.all())
            np.testing.assert_array_equal(out, src)

    def test_invalid_inputs(self):
        src = np.ones((3, 4))
        for sampler in (sample_nearest, sample_bilinear):
            with self.assertRaises(ValueError):
                sampler(src, -.1, 0)
        for H in (np.zeros((3, 3)), np.eye(2), np.array([[1,0,0],[0,1,0],[1,0,-1]])):
            for d in ("forward", "inverse"):
                with self.assertRaises(ValueError):
                    warp_image(src, H, (3, 4), d)
        for kwargs in (dict(direction="other"), dict(interpolation="bicubic")):
            with self.assertRaises(ValueError):
                warp_image(src, np.eye(3), (3, 4), **kwargs)
        with self.assertRaises(ValueError):
            warp_image(src, np.eye(3), (0, 3))


if __name__ == "__main__":
    unittest.main()
