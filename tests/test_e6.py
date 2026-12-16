"""E6. Verify the fixed sampling coordinates and the two local measurements."""
import unittest

import numpy as np

from experiments.e6 import WIDTHS, intensity, neighbor_difference, seam_columns, seam_step
from src.blending import blend_images


class BandTests(unittest.TestCase):
    def test_full_row_overlap_before_cropping(self):
        left = np.array([[1,1,1,1,1,1,1,0], [1,1,1,1,1,1,1,1]], bool)
        right = np.array([[0,0,1,1,1,1,1,1], [0,0,1,1,1,1,1,1]], bool)
        cols = seam_columns([left,right], (3,0,4,2))
        np.testing.assert_array_equal(cols, [1,2])
        self.assertEqual(seam_step(np.array([[9.,1.,1.,1.],[7.,7.,9.,9.]]), cols), 5.)

    def test_reject_other_layer_or_missing_pixels(self):
        m = np.ones((2,5), bool)
        with self.assertRaises(ValueError):
            seam_columns([m,m,m], (0,0,5,2))
        with self.assertRaises(ValueError):
            seam_columns([m,m], (0,0,6,2))

    def test_neighbor_pairs_are_weighted_equally(self):
        a = np.array([[1.,2.,5.],[3.,2.,1.]])
        self.assertAlmostEqual(neighbor_difference(a), (1+3+1+1+2+0+4)/7)

    def test_black_and_white_no_unsigned_wraparound(self):
        values = intensity(np.array([[[255]*3,[0]*3],[[255]*3,[0]*3]], np.uint8))
        self.assertAlmostEqual(seam_step(values, np.array([1,1])), 255)
        self.assertAlmostEqual(neighbor_difference(values), 127.5)

    def test_fixed_seam_on_linear_ramp(self):
        m = np.ones((2,401), bool)
        columns = seam_columns([m,m], (0,0,401,2))
        for w, expected in zip(WIDTHS, [200,20,4,1,.5], strict=True):
            a, valid = blend_images([np.zeros(m.shape),np.full(m.shape,200.)], [m,m], w)
            self.assertTrue(valid.all())
            self.assertAlmostEqual(seam_step(a,columns), expected)
