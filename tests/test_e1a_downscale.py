"""Exact copy geometry, retained indices, and empty matching results."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.e1a_downscale import run_downscaled, score_copy
from provided.test_pairs import downscaled_copy
from src.pipeline import Features


class TestDownscaled(unittest.TestCase):
    def test_pixel_centers_and_rounded_size(self):
        gray = np.zeros((720, 1280), np.uint8)
        for factor, width in [(1.5, 853), (2.0, 640), (3.0, 427)]:
            small, transform = downscaled_copy(gray, factor)
            self.assertEqual(small.shape, (round(720/factor), width))
            p = np.array([[600, 350]])
            expected = (p + .5) * [width/1280, small.shape[0]/720] - .5
            a = Features(np.zeros((3, 2)), {}, p, np.array([[1., 0.]]))
            b = Features(np.zeros((4, 2)), {}, np.vstack([expected.round(), [10, 10]]), np.eye(2))
            pair, ok, target, errors = score_copy(a, b, transform, .75)
            np.testing.assert_allclose(target, expected)
            np.testing.assert_array_equal(pair.matches, [[0, 0]])
            self.assertTrue(ok[0])
            self.assertLess(errors[0], 1.)

    def test_strict_two_pixel_threshold_and_repeated_destination(self):
        a = Features(np.zeros((3, 2)), {}, np.array([[0, 0], [1, 0]]),
                     np.array([[1., 0.], [1., 0.]]))
        b = Features(np.zeros((3, 2)), {}, np.array([[2, 0], [5, 5]]), np.eye(2))
        pair, ok, _, errors = score_copy(a, b, np.eye(3), .75)
        np.testing.assert_array_equal(pair.matches, [[0, 0], [1, 0]])
        np.testing.assert_array_equal(errors, [2., 1.])
        np.testing.assert_array_equal(ok, [False, True])

    def test_all_conditions_without_matches(self):
        with TemporaryDirectory() as tmp, patch("visualization.e1a_downscale.plot_downscaled"), \
                patch("builtins.print"):
            root = Path(tmp)
            p = root / "data/frames/set1/frame_000.jpg"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"test input")
            run_downscaled(root, dict(file=p.name), np.zeros((144, 192, 3), np.uint8))
            out = root / "results/experiments/E1a/downscaled"
            cfg = json.loads((out / "config.json").read_text(encoding="utf8"))
            self.assertEqual([c["factor"] for c in cfg["copies"]], [1.5, 2., 3.])
            with (out / "summary.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r["matches"] == "0" and not r["precision"] for r in rows))
