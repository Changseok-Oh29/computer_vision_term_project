"""Use disposable synthetic files only. Never load or change the student's annotations."""
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from visualization.checkpoints import Store


class ManualPointsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        directory = self.root / "data/frames/set1"
        directory.mkdir(parents=True)
        frames = []
        for i in range(4):
            name = f"frame_{i:03}.jpg"
            (directory / name).write_bytes(bytes([i]))
            frames.append(dict(file=name, width=1280, height=720))
        (directory / "summary.json").write_text(json.dumps(dict(saved=frames)))
        self.store = Store(self.root)
        self.start = self.store.state()
        self.points = {key: [[n, n, 1279-n, 719-n] for n in range(5)]
                       for key in ("0-1", "1-2", "2-3")}

    def test_half_pair_restored_only_in_draft(self):
        p = self.start["points"]
        p["0-1"][0] = [40, 50, None, None]
        saved = self.store.update(p, self.start["revision"], False)
        self.assertEqual(Store(self.root).state()["points"], p)
        with self.assertRaises(ValueError):
            self.store.update(p, saved["revision"], True)
        self.assertFalse(self.store.target.exists())

    def test_final_exact_structure_and_backup(self):
        draft = self.store.update(self.points, self.start["revision"], False)
        final = self.store.update(self.points, draft["revision"], True)
        self.assertEqual(json.loads(self.store.target.read_text()), self.points)
        self.assertFalse(self.store.draft.exists())
        changed = deepcopy(self.points)
        changed["1-2"][1][2] = 200
        d = self.store.update(changed, final["revision"], False)
        self.assertEqual(self.store.state()["final"], self.points)
        self.store.update(changed, d["revision"], True)
        backup = self.store.draft.with_name("set1.previous.json")
        self.assertEqual(json.loads(backup.read_text()), self.points)
        self.assertEqual(Store(self.root).state()["points"], changed)

    def test_bounds_nonintegers_and_duplicates(self):
        for row in [[-1, 1, 2, 3], [1280, 0, 2, 3], [0, 0, 0, 720],
                    [1.5, 1, 3, 2], [True, 2, 3, 4], [None, 3, 4, 1],
                    [1, 1, 125, 24], [11, 12, 1278, 718], [1, 2, 3]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.points["2-3"][0] = row
                self.store.update(self.points, self.start["revision"], False)

    def test_missing_rows_and_wrong_keys(self):
        self.points["0-1"].pop()
        with self.assertRaises(ValueError):
            self.store.validate(self.points, complete=True)
        del self.points["0-1"]
        with self.assertRaises(ValueError):
            self.store.validate(self.points, complete=True)

    def test_stale_revision(self):
        self.store.update(self.points, self.start["revision"], False)
        with self.assertRaises(ValueError):
            self.store.update(self.start["points"], self.start["revision"], False)
        self.assertEqual(self.store.state()["points"], self.points)

    def test_changed_input_detected(self):
        self.store.update(self.points, self.start["revision"], False)
        (self.root / "data/frames/set1/frame_000.jpg").write_bytes(b"other")
        with self.assertRaises(ValueError):
            Store(self.root).state()
