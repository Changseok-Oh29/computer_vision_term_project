"""E4 uses population variance of paired run totals."""
import unittest
import numpy as np

from experiments.e4 import ITERATIONS, THRESHOLDS, SEEDS, measure, summarize
from src.pipeline import Pair, Settings


class RansacExperimentTest(unittest.TestCase):
    def setUp(self):
        self.keys = ("0-1", "1-2")
        self.seeds = (42, 43)
        self.rows = [dict(iterations=20, tau_px=3, seed=s, pair=k, inliers=v)
                     for s,k,v in [(42,"0-1",10), (43,"0-1",16), (43,"1-2",18), (42,"1-2",20)]]

    def test_variance_of_sums(self):
        runs, result, individual = summarize(self.rows, self.keys, self.seeds)
        self.assertEqual([r["total"] for r in runs], [30,34])
        self.assertEqual(result["mean_inliers"], 32)
        self.assertEqual(result["variance"], 4)
        self.assertEqual([r["variance"] for r in individual], [9,1])

    def test_constant_total(self):
        self.rows[2]["inliers"] = 14
        self.assertEqual(summarize(self.rows,self.keys,self.seeds)[1]["variance"], 0)

    def test_invalid_groups(self):
        mixed = dict(self.rows[0], tau_px=10)
        for rows in [self.rows[1:],self.rows+self.rows[:1],[mixed]+self.rows[1:]]:
            with self.assertRaises(ValueError):
                summarize(rows, self.keys, self.seeds)

    def test_grid(self):
        self.assertEqual(ITERATIONS,(20,100,500))
        self.assertEqual(THRESHOLDS,(1,3,10))
        self.assertEqual(SEEDS,tuple(range(42,52)))

    def test_same_seeds_repeat_and_final_inliers(self):
        rng = np.random.default_rng(1)
        src = rng.uniform(0,800,(50,2))
        dst = src + 20 + rng.normal(0,.8,src.shape)
        dst[:5] += 100
        pair = Pair(np.zeros((len(src),2)), src, dst, {})
        def run():
            return measure({"0-1":pair}, Settings(), 20, 3, self.seeds)
        rows = run()
        self.assertEqual(rows, run())
        for row in rows:
            q = np.column_stack((src, np.ones(len(src)))) @ np.array(row["H"]).T
            errors = np.linalg.norm(q[:,:2]/q[:,2:]-dst,axis=1)
            self.assertEqual(row["inliers"], int((errors<3).sum()))
