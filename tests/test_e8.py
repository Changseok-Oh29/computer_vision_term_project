"""Test E8 using known transforms, including a pole between finite corners."""
import unittest

import numpy as np

from experiments.e8 import measure, render, summary_row, view_transform


class ReferenceTest(unittest.TestCase):
    def test_same_h_for_different_references(self):
        shapes = [(5,9)]*4
        hs = [np.diag([2.,2.,1.]), np.eye(3), np.eye(3)]
        a,_ = measure(shapes,hs,0)
        b,_ = measure(shapes,hs,1)
        self.assertEqual(a["frames"][0]["area_ratio"],1.)
        self.assertEqual(a["frames"][3]["area_ratio"],.25)
        self.assertEqual(b["frames"][0]["area_ratio"],4.)
        self.assertEqual(b["frames"][3]["area_ratio"],1.)
        self.assertEqual(b["full_canvas_wh"],[17,9])

    def test_offset_canvas_includes_both_endpoints(self):
        shift = [[1.,0.,-3.25],[0.,1.,0.],[0.,0.,1.]]
        r,_ = measure([(6,9)]*2,[shift],0)
        self.assertEqual(r["full_canvas_wh"],[13,6])
        self.assertEqual(r["frames"][-1]["area_ratio"],1.)

    def test_interior_pole_is_not_a_finite_area(self):
        # Last-to-first denominator 1-x/6 crosses zero inside 0 <= x <= 8.
        H = np.array([[1.,0.,0.],[0.,1.,0.],[-1/6,0.,1.]])
        r,c = measure([(5,9)]*2,[np.linalg.inv(H)],0)
        self.assertIsNone(r["full_canvas_wh"])
        self.assertIsNone(r["frames"][1]["area_ratio"])
        self.assertAlmostEqual(r["frames"][1]["zero_x_at_midrow"],6)
        self.assertIsNone(summary_row(r)["canvas_width"])
        self.assertEqual(summary_row(r)["first_ratio"],1.)
        v = view_transform(r,c,[11,7],(5,9))
        im = np.full((5,9,3),64,np.uint8)
        pic = render([im,im],r,v,2)
        self.assertEqual(pic.shape,(7,11,4))
        self.assertTrue(r["display"]["clipped"])
        self.assertIsNone(summary_row(r)["canvas_width"])

    def test_vertical_coordinate_can_cause_pole(self):
        H = np.array([[1.,0.,0.],[0.,1.,0.],[0.,-.25,1.]])
        r,_ = measure([(5,9)]*2,[np.linalg.inv(H)],0)
        self.assertFalse(r["bounded"])
        self.assertIsNone(r["frames"][-1]["zero_x_at_midrow"])

    def test_reject_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            measure([(5,9)],[np.eye(3)],0)
