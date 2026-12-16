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
    cli.add_argument("--experiment", choices=["E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"],
                     help="Experiments: E1a detectors, E1b descriptors, E2 ratio test, E3 homography, E4 RANSAC, E5 warping, E6 blending, E7 frame interval, E8 reference frame, E9 Set 2 parallax")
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
    options = sys.argv[1:] if argv is None else argv
    args = cli.parse_args(options)
    if args.experiment and any(token.startswith("--") and token.split("=")[0] != "--experiment"
                               for token in options):
        cli.error(f"Use --experiment {args.experiment} alone. This experiment has fixed settings.")
    if args.experiment == "E7":
        from experiments.e7 import run_e7
        try:
            run_e7(ROOT)
        except (OSError, ValueError) as exc:
            cli.error(str(exc))
        return 0
    if args.experiment == "E9":
        args.set_id = 2
    source = ROOT / "data" / "frames" / f"set{args.set_id}"
    try:
        frames, images = load_frames(source)
    except (OSError, KeyError, ValueError, cv2.error) as exc:
        cli.error(f"Cannot read {source}: {exc}")
    if args.experiment:
        try:
            if args.experiment == "E1a":
                from experiments.e1a import run_e1a
                run_e1a(ROOT, frames, images)
            elif args.experiment == "E1b":
                from experiments.e1b import run_e1b
                run_e1b(ROOT, frames[0], images[0])
            elif args.experiment == "E2":
                from experiments.e2 import run_e2
                run_e2(ROOT, frames, images)
            elif args.experiment == "E3":
                from experiments.e3 import run_e3
                run_e3(ROOT, frames, images)
            elif args.experiment == "E4":
                from experiments.e4 import run_e4
                run_e4(ROOT, frames, images)
            elif args.experiment == "E5":
                from experiments.e5 import run_e5
                run_e5(ROOT, frames, images)
            elif args.experiment == "E6":
                from experiments.e6 import run_e6
                run_e6(ROOT, frames, images)
            elif args.experiment == "E8":
                from experiments.e8 import run_e8
                run_e8(ROOT, frames, images)
            elif args.experiment == "E9":
                from experiments.e9 import run_e9
                run_e9(ROOT, frames, images)
        except (OSError, ValueError) as exc:
            cli.error(str(exc))
        return 0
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
