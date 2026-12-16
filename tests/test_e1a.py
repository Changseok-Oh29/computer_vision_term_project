"""Tests use synthetic correspondences and labels only."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from experiments.e1a import check_labels, draw_samples, run_adjacent, sample_settings, summarize
from src.pipeline import Settings


def group(n=80):
    xy = np.column_stack([np.arange(n)]*2)
    pair = SimpleNamespace(matches=xy, src=xy, dst=xy+1)
    return ("harris", 0, pair)


class AdjacentTests(unittest.TestCase):
    def test_review_settings_are_backward_compatible(self):
        original = sample_settings(Settings())
        for flag in ("gaussian_weighting", "trilinear", "clipping"):
            self.assertNotIn(flag, original)
            self.assertEqual(sample_settings(Settings(**{flag: True})), {**original, flag: True})

    def test_reproducible_sampling(self):
        groups = [group(), ("sift", 0, group(3)[2])]
        a = draw_samples(groups)
        self.assertEqual(a, draw_samples(groups))
        self.assertEqual(len(a), 53)
        self.assertEqual(len({(r["detector"], r["match_index"]) for r in a}), 53)
        self.assertNotEqual(a, draw_samples(groups, seed=43))

    def test_unsure_and_pending(self):
        groups = [group()]
        rows = draw_samples(groups, count=4)
        def score(labels):
            return list(summarize(groups, rows, labels))[0]
        self.assertEqual(score([None]*4)[4:], [None]*8)
        self.assertEqual(score(["unsure"]*4)[7:], [None, 0, 1, 0, 80])
        self.assertEqual(score(["correct"]*2+["incorrect", "unsure"])[4:],
                         [2, 1, 1, 2/3, .5, .75, 40, 60])

    def test_invalid_file(self):
        for payload in [None, {}, dict(sample_id="other", labels=["correct"]),
                        dict(sample_id="id", labels=[None]), dict(sample_id="id", labels=[]),
                        dict(sample_id="id", labels=["bad"])]:
            with self.assertRaises(ValueError):
                check_labels(payload, "id", 1)

    def test_complete_review(self):
        with TemporaryDirectory() as tmp, patch("experiments.e1a.run_pipeline") as run:
            root = Path(tmp)
            src = root / "data/frames/set1"
            src.mkdir(parents=True)
            frames = [dict(file="a.jpg"), dict(file="b.jpg")]
            for f in frames:
                (src / f["file"]).write_bytes(b"test")
            (root / "visualization").mkdir()
            (root / "visualization/e1a_review.html").write_text("__DATA__", encoding="utf-8")
            run.return_value = SimpleNamespace(pairs=[group(3)[2]])
            folder = root / "results/experiments/E1a/adjacent"
            with patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "Unscored"):
                    run_adjacent(root, frames, [0, 1])
                self.assertEqual(run.call_args.kwargs["until"], "matching")
                review = json.loads((folder / "review.html").read_text(encoding="utf-8"))
                self.assertEqual(review["labels"], [None]*6)
                self.assertNotIn("detector", review)
                labels = dict(sample_id=review["sample_id"], labels=["correct"]*6)
                annotations = root / "data/annotations/e1a"
                annotations.mkdir(parents=True)
                (annotations / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
                run_adjacent(root, frames, [0, 1])
                self.assertTrue((folder / "review_counts.png").exists())
                (src / "a.jpg").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    run_adjacent(root, frames, [0, 1])
                self.assertEqual(json.loads((annotations / "labels.json").read_text(encoding="utf-8")), labels)
