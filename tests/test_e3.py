"""E3 forward reprojection, independent check points and paired effects."""
import unittest

import numpy as np

from experiments.e3 import evaluate, fit_models, reductions
from src.pipeline import Settings, Pair
from src.homography import compute_homography, project_points, reprojection_error


class HomographyExperimentTest(unittest.TestCase):
    def test_pixel_distances_use_all_five(self):
        points = np.array([[0,0,3,4], [1,1,1,1], [2,1,2,1], [3,1,3,1], [4,1,4,1]])
        predicted, errors = evaluate(points, np.eye(3))
        np.testing.assert_equal(predicted, points[:,:2])
        np.testing.assert_equal(errors, [5,0,0,0,0])
        self.assertEqual(errors.mean(), 1)

    def test_forward_and_divide(self):
        H = [[1,0,4], [0,1,6], [1,0,1]]
        xy, err = evaluate(np.array([[1,2,3,4]]), H)
        np.testing.assert_allclose(xy, [[2.5,4]])
        self.assertEqual(err[0], .5)

    def test_infinite_projection_is_not_ignored(self):
        with self.assertRaises(ValueError):
            evaluate(np.array([[1,3,5,7]]), [[1,0,0],[0,1,0],[1,0,-1]])

    def test_effect_sign_and_interaction(self):
        np.testing.assert_allclose(reductions(dict(A=6,B=5,C=4,D=1)), [2,4,1,3,3,2])

    def test_refit_uses_corresponding_consensus(self):
        rng = np.random.default_rng(13)
        src = rng.uniform([0,0], [1280,720], (30,2))
        dst = src + [42,15] + rng.normal(0,.15,src.shape)
        dst[:4] += 200
        pair = Pair(np.zeros((30,2)), src, dst, {})
        models = fit_models(pair, Settings(iterations=35))
        for a,b,norm in [('A','C',False),('B','D',True)]:
            self.assertEqual(models[a]['sample'],models[b]['sample'])
            ids = models[a]['sample']
            four = compute_homography(src[ids], dst[ids], norm)
            mask = reprojection_error(src,dst,four)<3
            self.assertEqual(models[b]['consensus'], int(mask.sum()))
            final = compute_homography(src[mask],dst[mask],norm)
            np.testing.assert_allclose(models[a]['H'],four)
            np.testing.assert_allclose(project_points(src,models[b]['H']),project_points(src,final))
