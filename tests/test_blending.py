"""python -m unittest discover -s tests -p test_blending.py"""
import unittest

import numpy as np

from src.blending import blend_images, blend_pair, compute_alpha_map
from src.warping import warp_image


class BlendingTests(unittest.TestCase):
    def test_full_width_and_exclusive_regions(self):
        left = np.array([[0, 1, 1, 1, 1, 1, 0, 0]], bool)
        right = np.array([[0, 0, 1, 1, 1, 1, 1, 0]], bool)
        a = compute_alpha_map(left, right)
        np.testing.assert_allclose(a, [[0, 1, 1, 2/3, 1/3, 0, 0, 0]])
        im1 = np.full(left.shape, 30, np.uint8)
        im2 = np.full(right.shape, 90, np.uint8)
        out, valid = blend_pair(im1, im2, left, right)
        np.testing.assert_array_equal(out, [[0, 30, 30, 50, 70, 90, 90, 0]])
        np.testing.assert_array_equal(valid, left | right)

    def test_actual_black_and_invalid_colors(self):
        src = np.zeros((1, 5, 3), np.uint8)
        other = np.full_like(src, [200, 100, 40])
        left = np.ones(src.shape[:2], bool)
        right = np.array([[0, 1, 1, 1, 0]], bool)
        out, mask = blend_pair(src, other, left, right)
        self.assertTrue(mask.all())
        np.testing.assert_array_equal(out[0, 2], [100, 50, 20])
        np.testing.assert_array_equal(out[0, 0], [0, 0, 0])
        self.assertEqual(out.dtype, src.dtype)

    def test_each_row_has_its_own_extent(self):
        left = np.ones((2, 5), bool)
        right = np.array([[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]], bool)
        np.testing.assert_allclose(compute_alpha_map(left, right),
                                   [[1, .5, 0, 1, 1], [1, 1, 1, .5, 0]])

    def test_internal_gaps_are_not_blended(self):
        left = np.array([[1, 0, 1, 0, 1, 1, 1]], bool)
        right = np.array([[1, 1, 1, 0, 1, 0, 1]], bool)
        out, valid = blend_pair(np.full(left.shape, 6.), np.zeros(left.shape), left, right)
        np.testing.assert_allclose(out, [[6, 0, 4, 0, 2, 6, 0]])
        self.assertFalse(valid[0, 3])

    def test_hard_seam_even_and_odd(self):
        for expected in ([1, 1, 0, 0], [1, 1, 0, 0, 0]):
            m = np.ones((1, len(expected)), bool)
            np.testing.assert_array_equal(compute_alpha_map(m, m, 0)[0], expected)

    def test_centered_band_and_clipping(self):
        m = np.ones((1, 9), bool)
        np.testing.assert_allclose(compute_alpha_map(m, m, 4),
                                   [[1, 1, 1, .75, .5, .25, 0, 0, 0]])
        np.testing.assert_allclose(compute_alpha_map(m, m, 20), compute_alpha_map(m, m))

    def test_single_shared_pixel(self):
        m = np.ones((1, 1), bool)
        self.assertEqual(compute_alpha_map(m, m)[0, 0], .5)
        self.assertEqual(compute_alpha_map(m, m, 0)[0, 0], 0)

    def test_no_overlap_and_empty_row(self):
        a = np.array([[1, 0, 0], [0, 0, 0]], bool)
        b = np.array([[0, 0, 1], [0, 0, 0]], bool)
        out, valid = blend_pair(np.full(a.shape, 4), np.full(a.shape, 8), a, b)
        np.testing.assert_array_equal(out, [[4, 0, 8], [0, 0, 0]])
        np.testing.assert_array_equal(valid, a | b)

    def test_three_frames_without_intermediate_rounding(self):
        frames = [np.full((70, 3), v, np.uint8) for v in (0, 1, 1)]
        masks = [np.ones((70, 3), bool) for _ in frames]
        out, valid = blend_images(frames, masks)
        # 중앙의 (0.5 + 1)/2 = 0.75를 최종 한 번만 반올림한다.
        np.testing.assert_array_equal(out[:, 1], 1)
        self.assertTrue(valid.all())
        self.assertFalse(frames[0].any())

    def test_one_frame_is_independent(self):
        image = np.array([[2, 9]], np.float32)
        mask = np.array([[True, False]])
        out, valid = blend_images([image], [mask])
        np.testing.assert_array_equal(out, [[2, 0]])
        self.assertFalse(np.shares_memory(out, image))
        self.assertFalse(np.shares_memory(valid, mask))
        self.assertEqual(out.dtype, image.dtype)

    def test_warp_to_blend(self):
        images = [np.full((2, 5), v, np.uint8) for v in (10, 50, 90)]
        layers = [warp_image(img, [[1, 0, 2*i], [0, 1, 0], [0, 0, 1]], (2, 9))
                  for i, img in enumerate(images)]
        out, valid = blend_images(*zip(*layers))
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(out, [[10, 10, 10, 30, 50, 70, 90, 90, 90]] * 2)

    def test_invalid_inputs(self):
        img = np.ones((3, 4))
        m = np.ones(img.shape, bool)
        for width in (-1, 2.5, True):
            with self.assertRaises(ValueError):
                compute_alpha_map(m, m, width)
        for images, masks in [([], []), ([img], []), ([img], [m, m]),
                              ([img], [m.T]), ([img], [img]), ([img, img.T], [m, m.T])]:
            with self.assertRaises(ValueError):
                blend_images(images, masks)


if __name__ == "__main__":
    unittest.main()
