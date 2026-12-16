"""Known rotation, coverage diagnostics and a no-match E1b run."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.e1b import border_mask, compare_version, coverage, removal_settings, run_e1b
from experiments.e1a_downscale import score_copy
from provided.test_pairs import rotated_copy
from src.pipeline import Features, Settings


class TestBaseline(unittest.TestCase):
    def test_rotation_and_unfiltered_score(self):
        image = np.zeros((60, 100), np.uint8)
        image[25, 60] = 255
        copy, transform = rotated_copy(image, 90)
        self.assertEqual(copy[20, 45], 255)
        xy = np.array([[60, 25], [5, 30], [50, 30]])
        targets = np.array([[45, 20], [52, 30], [10, 10]])
        inside, possible = coverage(xy, targets, transform, copy.shape)
        np.testing.assert_array_equal(inside, [True, False, True])
        np.testing.assert_array_equal(possible, [True, False, False])
        a = Features(xy, {}, xy, np.eye(3))
        b = Features(targets, {}, targets, np.eye(3))
        pair, ok, _, _ = score_copy(a, b, transform, .75)
        self.assertEqual(len(pair.matches), 3)
        np.testing.assert_array_equal(ok, [True, False, False])

    def test_border_and_transitions(self):
        xy = np.array([[9, 7], [10, 5], [90, 15], [25, 45], [50, 4]])
        mask = border_mask(xy, (50, 100))
        np.testing.assert_array_equal(mask, [True, False, True, True, True])
        rows = [{"condition": "rotation_15"}]
        result = compare_version(rows, rows, [np.array([0, 1, 1, -1, 1])],
                                 [np.array([1, 0, 1, 1, -1])], mask)[0]
        self.assertEqual((result["gained"], result["lost"], result["delta_correct"]), (2, 1, 1))
        self.assertAlmostEqual(result["delta_pp"], 100 / 3)

    def test_single_removals_preserve_every_other_setting(self):
        cfg = Settings(gaussian_weighting=True, trilinear=True, clipping=True, ratio=.67)
        variants = removal_settings(cfg)
        self.assertEqual(set(variants), {"gaussian_weighting", "trilinear", "clipping"})
        for field, other in variants.items():
            self.assertEqual(vars(other), {**vars(cfg), field: False})
        with self.assertRaises(ValueError):
            removal_settings(Settings())

    def test_ablation_delta_against_full_version(self):
        rows = [{"condition": "rotation_15"}]
        result = compare_version(rows, rows, [np.array([1, 1, 1, 0])],
                                 [np.array([1, 1, -1, -1])], np.ones(4, dtype=bool),
                                 ("final", "without"))[0]
        self.assertEqual(result["delta_correct"], -1)
        self.assertEqual(result["delta_pp"], 25)
        self.assertEqual(result["final_matches"], 4)
        self.assertEqual(result["without_matches"], 2)

    def test_no_features(self):
        with TemporaryDirectory() as tmp, patch("visualization.e1b.plot_baseline"), patch("builtins.print"):
            root = Path(tmp)
            p = root / "data/frames/set1/frame_000.jpg"
            p.parent.mkdir(parents=True)
            p.write_bytes(b"test input")
            run_e1b(root, dict(file=p.name), np.zeros((144, 192, 3), np.uint8))
            folder = root / "results/experiments/E1b/baseline"
            self.assertTrue((folder.parent / "ablation/frame_comparison.png").is_file())
            self.assertTrue((folder.parent / "summary.csv").is_file())
            with (folder / "summary.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["condition"] for r in rows], [
                "downscale_1.5x", "downscale_2x", "downscale_3x",
                "rotation_15", "rotation_30", "rotation_90"])
            self.assertTrue(all(r["correct"] == "0" and not r["precision"] for r in rows))
            folder = folder.parent / "gaussian"
            for filename in ("comparison.csv", "border.csv"):
                with (folder / filename).open(encoding="utf-8") as stream:
                    changes = list(csv.DictReader(stream))
                self.assertEqual(len(changes), 6)
                self.assertTrue(all(not r["delta_pp"] and r["delta_correct"] == "0" for r in changes))
            with (folder.parent / "trilinear/comparison.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["gaussian_correct"], "0")
                self.assertEqual(row["trilinear_correct"], "0")
                self.assertNotIn("baseline_correct", row)
                self.assertEqual(row["delta_pp"], "")
            with (folder.parent / "trilinear/transitions.csv").open(encoding="utf-8") as stream:
                transitions = list(csv.DictReader(stream))
            self.assertEqual(len(transitions), 6 * 3 * 3)
            self.assertTrue(all(r["count"] == "0" for r in transitions))
            folder = folder.parent / "clipping"
            with (folder / "comparison.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["trilinear_correct"], "0")
                self.assertEqual(row["clipping_correct"], "0")
                self.assertNotIn("gaussian_correct", row)
                self.assertEqual(row["delta_pp"], "")
            with (folder / "components.csv").open(encoding="utf-8") as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])
            folder = folder.parent / "ablation"
            with (folder / "comparison.csv").open(encoding="utf-8") as stream:
                comparisons = list(csv.DictReader(stream))
            self.assertEqual(len(comparisons), 18)
            self.assertTrue(all(r["delta_correct"] == "0" and not r["delta_pp"] for r in comparisons))
            with (folder / "means.csv").open(encoding="utf-8") as stream:
                means = list(csv.DictReader(stream))
            self.assertEqual(len(means), 3)
            self.assertTrue(all(not r["mean_delta_pp"] for r in means))
            self.assertEqual((folder / "without_clipping/summary.csv").read_bytes(),
                             (folder.parent / "trilinear/summary.csv").read_bytes())
