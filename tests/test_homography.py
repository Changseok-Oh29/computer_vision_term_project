"""python -m unittest discover -s tests -p test_homography.py"""

import unittest

import numpy as np

from src.homography import (
    build_dlt_matrix, compute_homography, normalize_points, project_points,
    reprojection_error,
)


class HomographyTests(unittest.TestCase):
    def setUp(self):
        self.src = np.array([[50, 50], [1120, 60], [990, 650], [72, 530],
                             [350, 200], [600, 460], [830, 300], [400, 590]])
        self.dst = self.expected(self.src)

    @staticmethod
    def expected(points):
        # 정답 좌표는 구현한 투영 함수를 거치지 않고 직접 계산한다.
        x, y = points.T
        w = 0.0003*x - 0.0002*y + 1
        return np.column_stack(((1.2*x + 0.1*y - 90) / w, (-0.05*x + 0.9*y + 35) / w))

    def test_normalization(self):
        xy, T = normalize_points(self.src)
        np.testing.assert_allclose(xy.mean(axis=0), [0, 0], atol=1e-14)
        self.assertAlmostEqual(np.linalg.norm(xy, axis=1).mean(), np.sqrt(2))
        np.testing.assert_allclose(project_points(self.src, T), xy)

    def test_dlt_rows(self):
        A = build_dlt_matrix([[809, 209]], [[303, 245]])
        np.testing.assert_array_equal(A, [
            [809, 209, 1, 0, 0, 0, -245127, -63327, -303],
            [0, 0, 0, 809, 209, 1, -198205, -51205, -245],
        ])

    def test_recover_projective_map_on_unseen_points(self):
        check = np.array([[250, 700], [745, 115], [1200, 560]])
        for n in (4, 8):
            for norm in (False, True):
                with self.subTest(n=n, normalize=norm):
                    H = compute_homography(self.src[:n], self.dst[:n], normalize=norm)
                    np.testing.assert_allclose(project_points(check, H), self.expected(check),
                                               rtol=0, atol=1e-6)

    def test_overdetermined_noisy_data(self):
        dst = self.dst.copy()
        dst[0] += [0.2, -0.1]
        H = compute_homography(self.src, dst)
        self.assertLess(reprojection_error(self.src, self.dst, H).max(), 0.5)

    def test_pixel_distance_and_scale(self):
        errors = reprojection_error([[0, 0], [2, 3]], [[3, 4], [2, 3]], -2 * np.eye(3))
        np.testing.assert_allclose(errors, [5, 0])

    def test_zero_bottom_right_and_infinite_projection(self):
        H = np.array([[1, 0, 1], [0, 1, 0], [0.001, 0, 0]])
        dst = project_points(self.src, H)
        fitted = compute_homography(self.src, dst)
        np.testing.assert_allclose(project_points(self.src, fitted), dst, atol=1e-7)
        self.assertTrue(np.isnan(project_points([[0, 1]], H)).all())
        self.assertTrue(np.isposinf(reprojection_error([[0, 1]], [[1, 2]], H)[0]))

    def test_degenerate_data(self):
        for bad in ([[0, 0], [1, 1], [2, 2], [0, 3]],
                    [[0, 0], [1, 1], [0, 0], [1, 0]],
                    [[i, 3*i + 1] for i in range(8)]):
            for norm in (False, True):
                valid = self.src[:len(bad)]
                with self.assertRaises(ValueError):
                    compute_homography(bad, valid, normalize=norm)
                with self.assertRaises(ValueError):
                    compute_homography(valid, bad, normalize=norm)

    def test_input_validation(self):
        for src, dst in [(self.src[:3], self.dst[:3]), (self.src[:4], self.dst),
                         ([[np.nan, 0]], [[1, 1]]), (self.src[:, 0], self.dst)]:
            with self.assertRaises(ValueError):
                compute_homography(src, dst)
        with self.assertRaises(ValueError):
            normalize_points([[5, 5], [5, 5]])
        with self.assertRaises(ValueError):
            project_points(self.src, np.eye(2))


if __name__ == "__main__":
    unittest.main()
