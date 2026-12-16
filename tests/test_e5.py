"""E5. Verify coverage independently of color, splat spill and blending."""
import unittest

import numpy as np

from experiments.e5 import footprint, hole_mask, summarize, MODES
from src.chaining import transform_corners
from src.warping import warp_image


class WarpingExperimentTest(unittest.TestCase):
    def test_black_and_background(self):
        im = np.zeros((3, 4, 3), np.uint8)
        h = np.array([[1.,0.,2.],[0.,1.,1.],[0.,0.,1.]])
        area = footprint(transform_corners(im.shape, h), (7,8))
        self.assertEqual(area.sum(), 12)
        for mode in MODES:
            out, valid = warp_image(im, h, area.shape, *mode)
            self.assertFalse(out.any())
            self.assertFalse(hole_mask(area, valid).any())

    def test_polygon_not_bounding_box(self):
        vertices = np.array([[2,0],[4,2],[2,4],[0,2]])
        for p in (vertices, vertices[::-1]):
            y,x = np.ogrid[:5,:5]
            np.testing.assert_array_equal(footprint(p,(5,5)), abs(y-2)+abs(x-2) <= 2)

    def test_magnification_and_bilinear_residual_holes(self):
        im = np.zeros((2,2), np.uint8)
        h = np.array([[3,0,.25],[0,3,.25],[0,0,1]])
        area = footprint(transform_corners(im.shape, h), (5,5))
        self.assertEqual(area.sum(),9)
        counts = []
        for mode in MODES:
            _, valid = warp_image(im, h, area.shape, *mode)
            counts.append(int(hole_mask(area, valid).sum()))
        self.assertEqual(counts,[8,5,0,0])

    def test_perspective_membership(self):
        h = np.array([[1.46,.03,-2.7],[.16,1.15,2.7],[.013,-.016,1]])
        got = footprint(transform_corners((11,14), h), (22,23))
        inv = np.linalg.inv(h)
        for y,x in np.ndindex(got.shape):
            u,v,w = inv @ [x,y,1]
            self.assertEqual(got[y,x], 0 <= u/w <= 13 and 0 <= v/w <= 10)

    def test_sum_across_layers(self):
        rows = [dict(frame=i,direction=d,method=m,area_px=100+i*100,holes=i+1)
                for i in range(2) for d,m in MODES]
        for row in summarize(rows,2):
            self.assertEqual(row["total_holes"],3)
            self.assertAlmostEqual(row["hole_fraction"],.01)
        with self.assertRaises(ValueError):
            summarize(rows[:-1],2)
