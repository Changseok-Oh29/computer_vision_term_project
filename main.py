"""파노라마 명령행 진입점. 사용법은 python main.py --help."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from src.pipeline import DETECTORS, STEPS, Settings, run_pipeline
from src.outputs import save_json, save_result

ROOT = Path(__file__).resolve().parent


def parser():
    cli = argparse.ArgumentParser(description="Run the panorama pipeline on extracted frames.",
                                  allow_abbrev=False)
    cli.add_argument("--set", type=int, choices=(1, 2), default=1, dest="set_id",
                     help="input data/frames/setN (default: 1)")
    cli.add_argument("--detector", choices=(*DETECTORS, "both"), default="both",
                     help="keypoint detector (default: both, each with a SIFT descriptor)")
    cli.add_argument("--until", choices=STEPS, default="blending",
                     help="last stage to execute, inclusive (default: blending)")
    cli.add_argument("--reference", type=int, metavar="INDEX",
                     help="zero-based frame for chaining and later (default: left middle)")
    cli.add_argument("--visualize", action="store_true",
                     help="also draw figures for the completed stages")
    return cli


def load_frames(folder):
    frames = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))["saved"]
    if not frames:
        raise ValueError("No frames in summary.json")
    images = []
    for item in frames:
        path = folder / item["file"]
        data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None or image.shape[:2] != (item["height"], item["width"]):
            raise ValueError(f"Invalid image or dimensions: {path}")
        images.append(image)
    return frames, images


def print_progress(stage, result):
    detail = ""
    if stage == "detection":
        detail = [len(f.raw) for f in result.features]
    elif stage == "description":
        detail = [len(f.xy) for f in result.features]
    elif stage == "matching":
        detail = [len(p.matches) for p in result.pairs]
    elif stage == "ransac":
        detail = [f"{p.inliers.sum()}/{len(p.matches)}" for p in result.pairs]
    else:
        detail = f"{result.canvas.width} x {result.canvas.height}"
    print(f"  {stage:12} {detail}", flush=True)


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    source = ROOT / "data" / "frames" / f"set{args.set_id}"
    try:
        frames, images = load_frames(source)
    except (OSError, KeyError, ValueError, cv2.error) as exc:
        cli.error(f"Cannot read {source}: {exc}")
    if args.reference is not None and STEPS.index(args.until) < STEPS.index("chaining"):
        cli.error("--reference applies from chaining onwards")
    if len(images) < 2 and STEPS.index(args.until) >= STEPS.index("matching"):
        cli.error("Matching requires at least two frames")
    ref = (len(images)-1)//2 if args.reference is None else args.reference
    if not 0 <= ref < len(images):
        cli.error(f"--reference must be between 0 and {len(images)-1}")
    detectors = DETECTORS if args.detector == "both" else (args.detector,)
    settings = Settings()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = ROOT / "results" / "runs" / f"set{args.set_id}_{args.detector}_{args.until}_{stamp}"
    folder.mkdir(parents=True)
    print(f"Output: {folder}", flush=True)
    log = dict(command=["python", "main.py", *(sys.argv[1:] if argv is None else argv)],
               input=source.relative_to(ROOT).as_posix(), frames=frames,
               until=args.until, detectors=detectors, visualize=args.visualize,
               reference=ref if STEPS.index(args.until) >= STEPS.index("chaining") else None,
               settings=asdict(settings), runs={})
    save_json(folder / "config.json", log)
    if args.visualize:
        from visualization.render import render, compare

    runs = []
    for detector in detectors:
        print(f"Set {args.set_id} / {detector} / {len(images)} frames", flush=True)
        result = run_pipeline(images, detector, until=args.until, reference_index=ref,
                              visualize=args.visualize, settings=settings, progress=print_progress)
        target = folder / detector
        save_result(target, result, images, frames)
        log["runs"][detector] = dict(completed=result.completed, failure=result.failure)
        save_json(folder / "config.json", log)
        if result.failure:
            print(f"{detector}: {result.failure}", file=sys.stderr)
        if args.visualize:
            render(target, args.set_id, result, images, frames)
        # 비교 도표에는 점과 변환 행렬만 필요하다. 다음 검출기 전에 큰 배열을 해제한다.
        result.warped.clear()
        result.masks.clear()
        result.panorama = result.valid = None
        for feature in result.features:
            feature.detection.clear()
            feature.descriptors = feature.example = None
        runs.append(result)
    if args.visualize:
        compare(folder, args.set_id, runs, images, frames, source)
    return int(any(run.failure for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())
