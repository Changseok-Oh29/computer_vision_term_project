"""python -m unittest discover -s tests -p test_sift_detector.py"""

import unittest

import numpy as np

from src.sift_detector import (
    detect_and_describe_sift, detect_sift, dog_extrema, gaussian_octaves,
)
from src.sift_descriptor import describe_sift


def blob(width):
    y, x = np.indices((193, 225))
    return np.exp(-((x - 112)**2 + (y - 96)**2) / (2 * width**2))


class DetectorTests(unittest.TestCase):
    def test_octaves_and_scale_continuity(self):
        pyramid = list(gaussian_octaves(blob(5.2)))
        self.assertEqual([a.shape for a, _ in pyramid],
                         [(6, 193, 225), (6, 97, 113), (6, 49, 57)])
        for o in range(2):
            levels, sigmas = pyramid[o]
            self.assertAlmostEqual(sigmas[3], 2 * sigmas[0])
            np.testing.assert_array_equal(pyramid[o+1][0][0], levels[3, ::2, ::2])

    def test_all_26_neighbors_and_both_signs(self):
        for sign in (-1, 1):
            dog = np.zeros((3, 3, 3))
            dog[1, 1, 1] = sign
            np.testing.assert_array_equal(dog_extrema(dog), [[1, 1, 1]])
            for idx in np.ndindex(dog.shape):
                if idx == (1, 1, 1):
                    continue
                for value in (sign, 2 * sign):
                    dog[idx] = value
                    self.assertEqual(len(dog_extrema(dog)), 0, idx)
                dog[idx] = 0

    def test_contrast_and_boundaries(self):
        dog = np.zeros((5, 7, 9))
        dog[0, 2, 4], dog[2, 3, 0], dog[2, 3, 4] = 1, -1, -.03
        self.assertEqual(len(dog_extrema(dog, .03)), 0)
        np.testing.assert_array_equal(dog_extrema(dog, .02), [[2, 3, 4]])

    def test_blob_doubling(self):
        for octave in range(3):
            st = {}
            xy, sigma = detect_sift(blob(2.6 * 2**octave), contrast_threshold=.04, stages=st)
            np.testing.assert_array_equal(xy, [[112, 96]])
            self.assertEqual(st["octave"][0], octave)
            self.assertEqual(st["level"][0], 2)
            self.assertAlmostEqual(sigma[0], 1.6 * 2**(octave + 2/3))
            self.assertLess(st["response"][0], -.04)

    def test_descriptor_uses_selected_scale(self):
        st = {}
        xy, d = detect_and_describe_sift(blob(5.2), contrast_threshold=.04, stages=st)
        np.testing.assert_array_equal(xy, [[112, 96]])
        np.testing.assert_array_equal(xy, st["xy"][st["indices"]])
        _, expected = describe_sift(st["gaussian"][1][2], [[56, 48]],
                                    sigma=None, spacing=2**(2/3))
        self.assertEqual(d.shape, (1, 128))
        np.testing.assert_allclose(d, expected, atol=1e-12)

    def test_uniform_image(self):
        xy, d = detect_and_describe_sift(np.full((80, 80), 123, np.uint8))
        self.assertEqual(xy.shape, (0, 2))
        self.assertEqual(d.shape, (0, 128))

    def test_invalid_settings(self):
        for params in [dict(octaves=1), dict(scales=0), dict(sigma0=0),
                       dict(contrast_threshold=-.1)]:
            with self.assertRaises(ValueError):
                detect_sift(np.zeros((32, 32)), **params)


if __name__ == "__main__":
    unittest.main()
