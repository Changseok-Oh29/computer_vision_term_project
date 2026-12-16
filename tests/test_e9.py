"""E9 uses measured differences on valid pixels, including actual black pixels."""
from types import SimpleNamespace
import unittest
import numpy as np

from experiments.e9 import compare_patch, pair_stats


class ParallaxTest(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((4,5,3), np.uint8)
        self.b = np.full_like(self.a,255)
        self.m = np.ones((4,5),bool)

    def test_unsigned_black_white_and_symmetry(self):
        for a,b in [(self.a,self.b),(self.b,self.a)]:
            n,d = compare_patch(a,b,self.m,self.m,(1,1,3,2))
            self.assertEqual(n,6)
            self.assertAlmostEqual(d,255)

    def test_roi_masks_and_color_order(self):
        self.b[1,1] = [0,0,100]
        left, right = self.m.copy(), self.m.copy()
        left[1,2] = right[1,3] = False
        n,d = compare_patch(self.a,self.b,left,right,(1,1,3,1))
        self.assertEqual(n,1)
        self.assertAlmostEqual(d,29.9)

    def test_no_padding_or_empty_roi(self):
        for box in [(0,1,7,1),(-1,0,1,1),(0,0,0,2),(0,0,2,2)]:
            with self.assertRaises(ValueError):
                compare_patch(self.a,self.b,self.m,~self.m,box)

    def test_ratio_counts_final_inliers(self):
        p = SimpleNamespace(matches=np.zeros((4,2)),inliers=np.array([True,False,True,True]))
        failed = SimpleNamespace(matches=[],inliers=None)
        good, bad = pair_stats([p,failed])
        self.assertEqual(good["inlier_ratio"],.75)
        self.assertEqual((bad["left"],bad["right"]),(1,2))
        self.assertIsNone(bad["inlier_ratio"])
