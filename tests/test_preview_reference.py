"""무한 경계를 지나는 사진의 미리보기 방향을 확인한다."""
import unittest

import numpy as np

from visualization.preview_reference import inverse_overlay


class TestReferencePreview(unittest.TestCase):
    def test_center_side_for_either_edge_and_matrix_sign(self):
        frame = np.full((5, 9, 3), 100, dtype=np.uint8)
        # x=1 또는 x=7에서 발산한다. 원본 중심 (4,2)는 출력 (4,2)로 간다.
        for k in (1/3, -1/3):
            H = np.array([[1.,0.,0.], [0.,1.,0.], [k,0.,1-4*k]])
            for factor in (1., -1.):
                with self.subTest(k=k, factor=factor):
                    out = np.zeros((5, 9, 4), np.uint8)
                    labels = np.zeros((5, 9), np.int32)
                    inverse_overlay(frame, factor * H, out, labels, 0)
                    self.assertEqual(labels[2, 4], 1)
                    np.testing.assert_array_equal(out[2, 4], [100,100,100,255])

    def test_center_at_infinity(self):
        frame = np.zeros((5, 9, 3), np.uint8)
        H = np.array([[1.,0.,0.], [0.,1.,0.], [1.,0.,-4.]])
        with self.assertRaisesRegex(ValueError, "center projects to infinity"):
            inverse_overlay(frame, H, np.zeros((5, 9, 4)), np.zeros((5, 9)), 0)
