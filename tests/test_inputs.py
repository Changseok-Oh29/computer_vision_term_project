"""Check the submitted inputs without using any generated results or MP4 files."""
import json
from pathlib import Path
import unittest

from experiments import e1a, e3, e7
from main import load_frames

ROOT = Path(__file__).resolve().parents[1]


class SubmissionTests(unittest.TestCase):
    def test_default_frames(self):
        for dataset, expected in (("set1", 4), ("set2", 7)):
            frames, images = load_frames(ROOT / "data/frames" / dataset)
            self.assertEqual(len(frames), expected)
            self.assertTrue(all(im.shape == (720, 1280, 3) for im in images))

    def test_manual_inputs(self):
        path = ROOT / "data/annotations/e1a/labels.json"
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        # The full E1a run separately recomputes this hash from the matching rows.
        self.assertRegex(payload["sample_id"], r"^[0-9a-f]{64}$")
        e1a.check_labels(payload, payload["sample_id"], 2 * 3 * e1a.PER_GROUP)
        points, _ = e3.load_points(ROOT)
        self.assertEqual(set(points), {"0-1", "1-2", "2-3"})
        self.assertEqual(e7.manual(ROOT)[0].shape, (5, 4))

    def test_interval_frames_are_included(self):
        for step in e7.INTERVALS:
            self.assertTrue((ROOT / f"data/frames/E7/every_{step}/summary.json").is_file())
        _, groups, counts = e7.inputs(ROOT)
        self.assertEqual(counts, {5: 63, 15: 21, 30: 11, 60: 6})
        for ids in groups.values():
            self.assertEqual((ids[0], ids[-1]), (60, 300))
