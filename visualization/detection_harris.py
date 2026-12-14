"""프로젝트 루트에서 python -m visualization.detection_harris --set1 으로 실행한다."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
if not __package__:  # VS Code에서 이 파일을 직접 실행하는 경우
    sys.path.insert(0, str(ROOT))

from src.harris import detect_harris


def print_shapes(bgr, stages, xy, scores, params):
    """필터의 임시 패딩 크기와 실제로 얻은 출력 shape을 구분해 표시한다."""
    print(f"Input BGR       {bgr.shape} {bgr.dtype}")
    gray = stages["gray"]
    print(f"Grayscale       {gray.shape} {gray.dtype}")
    for label, size, keys in [
        ("Sobel", 3, ("ix", "iy")),
        ("Gaussian", params["gaussian_size"], ("sxx", "syy", "sxy")),
        ("NMS", params["nms_size"], ("keep",)),
    ]:
        if label == "NMS":
            print(f"Response        {stages['response'].shape}")
            count = np.count_nonzero(stages["candidates"])
            print(f"Threshold       {stages['threshold']:.6g} | {count:,} candidate pixels")
        pad = size // 2
        padded = tuple(n + 2 * pad for n in gray.shape)
        print(f"{label:<10} {size}x{size}, pad={pad} | padded {padded}")
        for key in keys:
            print(f"  {key:<14}{stages[key].shape}")
    print(f"Keypoints (x,y) {xy.shape} | scores {scores.shape}")


def draw_corners(bgr, xy):
    marked = bgr.copy()
    for x, y in xy:
        center = (int(x), int(y))
        cv2.circle(marked, center, 2, (28, 23, 15), 2, cv2.LINE_AA)
        cv2.circle(marked, center, 2, (0, 225, 255), 1, cv2.LINE_AA)
    return marked


def save_overview(path, bgr, marked, stages, params):
    """모든 그림은 검출이 끝난 뒤에 그린다. 색상 범위 조정은 표시용이다."""
    fig = Figure(figsize=(14, 18), facecolor="#F4F6F7")
    fig.text(0.05, 0.962, "Harris corner detection", fontsize=28, weight="bold", color="#102E40")
    fig.text(0.05, 0.936, f"{path.stem.removesuffix('_stages')}    /    {bgr.shape[1]} × {bgr.shape[0]} px"
             f"    /    Fixed scale    /    {stages['keep'].sum():,} corners", fontsize=13, color="#356377")
    axes = fig.subplots(4, 2)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.035, wspace=0.055, hspace=0.19)

    def panel(index, title, data, **style):
        ax = axes.flat[index - 1]
        ax.set_title(f"{index:02d}   {title}", loc="left", pad=8, fontsize=14,
                     weight="bold", color="#10364A")
        ax.imshow(data, interpolation="nearest", **style)
        ax.set_axis_off()

    panel(1, "Input", bgr[:, :, ::-1])
    panel(2, "Grayscale   /   [0, 1]", stages["gray"], cmap="gray", vmin=0, vmax=1)
    panel(3, "Horizontal gradient   /   Ix", stages["ix"], cmap="gray", vmin=-2, vmax=2)
    panel(4, "Vertical gradient   /   Iy", stages["iy"], cmap="gray", vmin=-2, vmax=2)
    response = stages["response"]
    limit = max(float(np.percentile(np.abs(response), 99)), 1e-12)
    panel(5, "Response   /   red +    blue −", response, cmap="RdBu_r", vmin=-limit, vmax=limit)
    candidates = stages["candidates"] > 0
    panel(6, f"Above {params['threshold_ratio']:.1%} of peak   /   {candidates.sum():,} pixels",
          candidates, cmap="gray", vmin=0, vmax=1)
    n = params["nms_size"]
    panel(7, f"NMS   /   {n} × {n} neighborhood", stages["keep"], cmap="gray", vmin=0, vmax=1)
    panel(8, "Retained corners", marked[:, :, ::-1])
    fig.savefig(path, dpi=180)


def detect_frame(path):
    # 한글 경로도 지원하도록 파일 읽기와 이미지 디코딩을 분리한다.
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    stages = {}
    xy, scores = detect_harris(gray, stages=stages)
    return bgr, xy, scores, stages


def save_overlay(path, marked):
    ok, png = cv2.imencode(".png", marked)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    path.write_bytes(png.tobytes())


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def output_name(params):
    return f"t{params['threshold_ratio']:g}_nms{params['nms_size']}"


def run_set1(source, out):
    """summary.json에 등록된 추출 프레임 전체를 동일한 설정으로 검출한다."""
    records = json.loads((source / "summary.json").read_text(encoding="utf-8"))["saved"]
    if not records:
        raise ValueError("No frames in summary.json")
    rows, points = [], []
    fig = Figure(figsize=(15, 1.7 + 4.65 * ((len(records) + 1) // 2)), facecolor="#f5f8fa")
    axes = fig.subplots((len(records) + 1) // 2, 2, squeeze=False)
    fig.subplots_adjust(left=.03, right=.97, top=.83, bottom=.04, wspace=.045, hspace=.22)
    for ax in axes.flat:
        ax.set_axis_off()

    for ax, record in zip(axes.flat, records):
        path = source / record["file"]
        bgr, xy, scores, stages = detect_frame(path)
        params = stages["params"]
        if not rows:
            folder = out / output_name(params)
            stats = ROOT / "results/pipeline/01_detection/harris/statistics" / output_name(params)
            folder.mkdir(parents=True, exist_ok=True)
            stats.mkdir(parents=True, exist_ok=True)
            n = params["nms_size"]
            fig.text(.03, .94, "Harris corner detection   /   Set 1", size=24,
                     weight="bold", color="#122f44")
            fig.text(.03, .896, f"Threshold   {params['threshold_ratio']:.0%} of each frame peak"
                     f"      /      NMS   {n} × {n}      /      Gaussian   {params['gaussian_size']} × "
                     f"{params['gaussian_size']}     sigma {params['sigma']}      /      alpha {params['alpha']}",
                     size=13, color="#365974")
            print(params)
        h, w = bgr.shape[:2]
        if (w, h) != (record["width"], record["height"]):
            raise ValueError(f"Frame dimensions differ from summary.json: {path}")
        cells = (xy[:, 1] * 8 // h) * 8 + xy[:, 0] * 8 // w
        rows.append(dict(frame=path.name, src_frame=record["src_frame"], **params,
                         peak=float(stages["response"].max()), threshold=float(stages["threshold"]),
                         candidate_pixels=np.count_nonzero(stages["candidates"]),
                         corners=len(xy), occupied_cells_of_64=len(np.unique(cells))))
        points.extend((path.name, int(x), int(y), float(score))
                      for (x, y), score in zip(xy, scores, strict=True))
        print(f"{path.name}   T={stages['threshold']:.6f}   "
              f"candidates={rows[-1]['candidate_pixels']:,}   corners={len(xy):,}")
        marked = draw_corners(bgr, xy)
        save_overlay(folder / f"set1_{path.stem}_corners.png", marked)
        ax.imshow(bgr[:, :, ::-1])
        ax.scatter(xy[:, 0], xy[:, 1], s=8, facecolors="#ffe448", edgecolors="#0b2939",
                   linewidths=.72)
        ax.set(xlim=(-.5, w-.5), ylim=(h-.5, -.5))
        ax.set_title(f"{path.stem}    /    source {record['src_frame']}", loc="left",
                     fontsize=14, color="#122f44", pad=9)
        ax.set_title(f"{len(xy):,} corners", loc="right", fontsize=15,
                     color="#006c65", weight="bold", pad=9)

    save_table(stats / "set1_summary.csv", rows)
    with (stats / "set1_keypoints.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "response"])
        writer.writerows(points)
    fig.savefig(folder / "set1_comparison.png", dpi=180)
    print(folder, stats, sep="\n")


def main():
    parser = argparse.ArgumentParser(description="Inspect fixed-scale Harris detection.")
    source = ROOT / "data/frames/set1"
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--image", type=Path, default=source / "frame_000.jpg")
    group.add_argument("--set1", action="store_true", help="Process all extracted Set 1 frames")
    parser.add_argument("--out", type=Path, default=ROOT / "results/pipeline/01_detection/harris")
    args = parser.parse_args()
    if args.set1:
        run_set1(source, args.out)
        return

    bgr, xy, scores, stages = detect_frame(args.image)
    params = stages["params"]
    print(args.image.name, params)
    print_shapes(bgr, stages, xy, scores, params)
    folder = args.out / output_name(params)
    folder.mkdir(exist_ok=True, parents=True)
    prefix = f"{args.image.parent.name}_{args.image.stem}"
    marked = draw_corners(bgr, xy)
    overlay = folder / f"{prefix}_corners.png"
    save_overlay(overlay, marked)
    overview = folder / f"{prefix}_stages.png"
    save_overview(overview, bgr, marked, stages, params)
    print(overlay, overview, sep="\n")


if __name__ == "__main__":
    main()
