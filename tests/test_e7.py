"""E7 tests run with synthetic transforms and disposable point files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.e7 import INTERVALS, endpoint, measure, sample_ids, summarize
from visualization.checkpoints import Store


class IntervalTests(unittest.TestCase):
    def test_same_endpoints_and_pair_counts(self):
        for step, n in zip(INTERVALS, (48,16,8,4)):
            ids = sample_ids(step)
            self.assertEqual((ids[0],ids[-1],len(ids)-1),(60,300,n))
            self.assertTrue(np.all(np.diff(ids)==step))
        with self.assertRaises(ValueError):
            sample_ids(20)

    def test_forward_order(self):
        shift = np.array([[1,0,7],[0,1,8],[0,0,1]])
        scale = np.diag([3,2,1])
        np.testing.assert_allclose(endpoint([shift,scale]),scale @ shift)

    def test_mean_of_distances_including_large_error(self):
        pts = np.array([[0,0,0,0],[1,1,1,1],[2,2,2,2],[3,3,3,3],[4,4,10,12]])
        _, errors = measure([np.eye(3)],pts)
        self.assertEqual(errors.mean(),2)
        with self.assertRaises(ValueError):
            measure([np.eye(3)],pts[:4])

    def test_pilot_and_other_conditions_not_in_average(self):
        rows = [dict(interval=60,src=i,dst=i+60,inliers=n)
                for n,i in enumerate(range(60,300,60),start=5)]
        extra = [dict(interval=30,src=60,dst=90,inliers=99)]
        mats = np.repeat(np.eye(3)[None],4,axis=0)
        pts = np.zeros((5,4))
        row, values = summarize(60,rows+extra,mats,pts)
        self.assertEqual(row["mean_inliers"],6.5)
        self.assertEqual(len(values),5)
        with self.assertRaises(ValueError):
            summarize(60,rows[::-1],mats,pts)

    def test_e7_save_separate_from_e3(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root/"data/frames/E7/every_60"
            folder.mkdir(parents=True)
            frames = []
            for i in range(6):
                name = f"frame_{i:03}.jpg"
                (folder/name).write_bytes(bytes([i]))
                frames.append(dict(file=name,src_frame=60*i,width=1280,height=720))
            (folder/"summary.json").write_text(json.dumps(dict(saved=frames)))
            store = Store(root,"E7")
            self.assertEqual(store.images,[bytes([1]),bytes([5])])
            pts = {"60-300":[[1000+i,20+i,50+i,10+i] for i in range(5)]}
            draft = store.update(pts,store.state()["revision"],False)
            store.update(pts,draft["revision"],True)
            self.assertEqual(json.loads((root/"data/checkpoints/e7.json").read_text()),pts)
            self.assertFalse((root/"data/checkpoints/set1.json").exists())
