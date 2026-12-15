"""기본 파이프라인의 단계 경계, 실패 처리, 명령행 저장 규칙."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import main
from src.pipeline import DETECTORS, STEPS, Settings, run_pipeline


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(7).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        # 고대비 원을 넣어 작은 합성 영상에도 DoG 극값이 생기게 한다.
        y, x = np.indices(self.image.shape[:2])
        for a, b in [(30, 25), (60, 47), (80, 72), (95, 38), (37, 62)]:
            self.image[(x-a)**2 + (y-b)**2 <= 4**2] = 255
        self.images = [self.image] * 4

    def test_detection_only(self):
        with patch("src.pipeline.describe_sift") as fixed, patch("src.pipeline.describe_at_scales") as scaled:
            for detector in DETECTORS:
                result = run_pipeline([self.image], detector, until="detection")
                self.assertIsNone(result.features[0].descriptors)
                self.assertTrue(len(result.features[0].raw))
            fixed.assert_not_called()
            scaled.assert_not_called()

    def test_each_stop_is_inclusive(self):
        for i, stage in enumerate(STEPS):
            with self.subTest(stage=stage):
                seen = []
                r = run_pipeline(self.images, "harris", settings=Settings(iterations=12),
                                 until=stage, progress=lambda step, _: seen.append(step))
                self.assertIsNone(r.failure)
                self.assertEqual(r.reference, 1)
                self.assertEqual(seen, list(STEPS[:i+1]))
                self.assertEqual(r.completed, stage)
                self.assertEqual(bool(r.pairs), i >= 2)
                self.assertEqual(any(p.H is not None for p in r.pairs), i >= 3)
                self.assertEqual(r.canvas is not None, i >= 4)
                self.assertEqual(len(r.warped), 4 if i >= 5 else 0)
                self.assertEqual(r.panorama is not None, i == 6)

    def test_reference(self):
        r = run_pipeline(self.images[:3], "harris", reference_index=2,
                         settings=Settings(iterations=12), until="chaining")
        self.assertEqual(r.reference, 2)
        np.testing.assert_allclose(r.to_reference[2], np.eye(3))
        with self.assertRaises(ValueError):
            run_pipeline(self.images, "harris", reference_index=4)

    def test_insufficient_matches(self):
        blank = np.zeros_like(self.image)
        for detector in DETECTORS:
            r = run_pipeline([blank, blank], detector)
            self.assertEqual(r.completed, "matching")
            self.assertIn("need 4 matches", r.failure)
            self.assertIsNone(r.canvas)
            self.assertIsNone(r.panorama)

    def test_visualization_data_preserves_descriptors(self):
        for detector in DETECTORS:
            a, b = [run_pipeline([self.image], detector, until="description",
                                 visualize=flag).features[0] for flag in (False, True)]
            np.testing.assert_array_equal(a.descriptors, b.descriptors)
            np.testing.assert_array_equal(b.xy, b.raw[b.indices])
            self.assertIsNone(a.example)
            self.assertGreater(len(b.xy), 0)
            self.assertEqual(b.example["vector"].shape, (128,))

    def test_cli_outputs(self):
        with TemporaryDirectory() as tmp, patch.object(main, "ROOT", Path(tmp)), redirect_stdout(io.StringIO()):
            folder = Path(tmp) / "data/frames/set2"
            folder.mkdir(parents=True)
            frames = []
            for i in range(2):
                name = f"frame_{i:03}.jpg"
                (folder / name).write_bytes(cv2.imencode(".jpg", self.image)[1].tobytes())
                frames.append(dict(file=name, height=96, width=128, src_frame=i))
            (folder / "summary.json").write_text(json.dumps(dict(saved=frames)), encoding="utf-8")
            args = ["--set", "2", "--until", "matching"]
            self.assertEqual(main.main(args), 0)
            runs = Path(tmp) / "results/runs"
            run, = runs.iterdir()
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["command"][2:], args)
            for detector in DETECTORS:
                self.assertEqual(config["runs"][detector]["completed"], "matching")
                self.assertTrue((run / detector / "03_matching/summary.csv").is_file())
                self.assertFalse((run / detector / "04_ransac").exists())
            self.assertEqual(main.main(args), 0)
            self.assertEqual(len(list(runs.iterdir())), 2)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main.main(args + ["--reference", "0"])
            self.assertEqual(error.exception.code, 2)
