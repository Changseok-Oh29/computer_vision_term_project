"""python -m unittest discover -s tests -p test_chaining.py"""

import unittest

import numpy as np

from src.chaining import chain_homographies, compute_canvas, transform_corners
from src.homography import project_points


def shift(x, y):
    return np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])


class ChainingTests(unittest.TestCase):
    def test_noncommuting_steps_every_reference(self):
        # 프레임 0에서 각 프레임으로 가는 변환은 미리 알고 있다.
        poses = [np.eye(3), shift(35, -12),
                 np.array([[1.1, .02, 31], [.03, .94, 14], [.0003, -.0001, 1]]),
                 np.array([[.9, -.2, -40], [.2, .9, 21], [0., 0., 1.]])]
        pairs = [b @ np.linalg.inv(a) for a, b in zip(poses, poses[1:])]
        points = np.array([[19, 25], [80, 150], [201, 90]])
        for r in range(len(poses)):
            G = chain_homographies(pairs, r)
            np.testing.assert_array_equal(G[r], np.eye(3))
            for i, pose in enumerate(poses):
                observed = project_points(project_points(points, pose), G[i])
                np.testing.assert_allclose(observed, project_points(points, poses[r]), atol=1e-9)
        np.testing.assert_allclose(chain_homographies(pairs), chain_homographies(pairs, 2))

    def test_single_image_pixel_centers(self):
        G = chain_homographies([])
        canvas = compute_canvas([(720, 1280, 3)], G)
        self.assertEqual((canvas.width, canvas.height), (1280, 720))
        np.testing.assert_equal(canvas.corners[0], [[0, 0], [1279, 0], [1279, 719], [0, 719]])

    def test_long_chain_different_scales(self):
        for n in (2, 4, 6, 11, 21, 63, 101):
            pairs = [shift(-7, 2) * (-1e30 if i % 2 else 1e-30) for i in range(n-1)]
            G = chain_homographies(pairs)
            for i in range(n):
                diff = n // 2 - i
                np.testing.assert_allclose(G[i], shift(-7*diff, 2*diff), atol=1e-10)

    def test_fractional_bounds_and_unequal_shapes(self):
        shapes = [(3, 4), (2, 5), (4, 2)]
        G = np.array([shift(-2.4, 1.1), np.eye(3), shift(5.2, -1.3)])
        canvas = compute_canvas(shapes, G)
        self.assertEqual((canvas.width, canvas.height), (11, 7))
        np.testing.assert_array_equal(canvas.translation, shift(3, 2))
        for i, shape in enumerate(shapes):
            np.testing.assert_allclose(transform_corners(shape, canvas.homographies[i]),
                                       canvas.corners[i])
        self.assertTrue((canvas.corners >= 0).all())
        self.assertTrue((canvas.corners <= [canvas.width-1, canvas.height-1]).all())

    def test_interior_or_edge_at_infinity(self):
        for offset in (-2., -4.):
            H = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., offset]])
            with self.assertRaisesRegex(ValueError, "infinity"):
                compute_canvas([(4, 5)], [H])

    def test_invalid_inputs(self):
        for r in (-1, 2, True, 0.5):
            with self.assertRaises(ValueError):
                chain_homographies([np.eye(3)], r)
        for H in (np.eye(2), np.ones((3, 3)), np.full((3, 3), np.inf)):
            with self.assertRaises(ValueError):
                chain_homographies([H])
        for shapes in ([], [(1, 0)], [(2, 2), (2, 2)]):
            with self.assertRaises(ValueError):
                compute_canvas(shapes, [np.eye(3)])


if __name__ == "__main__":
    unittest.main()
