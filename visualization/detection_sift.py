"""Set 1 SIFT 검출 결과. python -m visualization.detection_sift"""

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.sift_detector import detect_and_describe_sift


def plot_frame(rgb, st, name, target):
    """원본 좌표 위에 전체 검출점을 그리고 같은 구역을 옥타브별로 확대한다."""
    xy, sigma, octave = st["xy"], st["sigma"], st["octave"]
    colors = ["#00f8ff", "#ffdc38", "#ff6ba5"]
    fig = Figure(figsize=(13, 11.8), facecolor="#102333")
    fig.text(.043, .948, f"SIFT keypoints    /    {name}", size=21, color="white", weight="bold")
    fig.text(.043, .914, f"{len(xy):,} detected    ·    {len(st['indices']):,} with descriptors"
             "    ·    circle radius = √2 × σ in original pixels", size=12, color="#c3d7e4")

    def draw(ax, o, width):
        mask = octave == o
        diameter = 2 * np.sqrt(2) * sigma[mask]
        for color, lw in [("#10233399", width + .75), (colors[o], width)]:
            ax.add_collection(EllipseCollection(
                diameter, diameter, np.zeros_like(diameter), units="xy", offsets=xy[mask],
                offset_transform=ax.transData, facecolors="none", edgecolors=color, linewidths=lw))

    ax = fig.add_axes([.04, .33, .92, .57])
    ax.imshow(rgb)
    ax.set_axis_off()
    for o in range(3):
        draw(ax, o, .72)
    h, w = rgb.shape[:2]
    x, y, size = int(.40*w), int(.37*h), int(.36*h)
    ax.add_patch(Rectangle((x, y), size, size * .72, fill=False, ec="white", lw=1.6, ls="--"))
    for o in range(3):
        left = .042 + o*.311
        n = np.count_nonzero(octave == o)
        fig.text(left, .288, f"Octave {o}    /    {n:,} points in frame",
                 color=colors[o], weight="bold", size=12)
        ax = fig.add_axes([left, .047, .291, .231])
        ax.imshow(rgb)
        ax.set(xlim=(x, x+size), ylim=(y+size*.72, y))
        draw(ax, o, 1.1)
        ax.set_axis_off()
    fig.savefig(target, dpi=150)


def main():
    source = ROOT / "data/frames/set1"
    stats = ROOT / "results/pipeline/01_detection/sift/statistics"
    figs = ROOT / "results/pipeline/01_detection/sift"
    for folder in (stats, figs):
        folder.mkdir(parents=True, exist_ok=True)
    frames = json.loads((source / "summary.json").read_text(encoding="utf-8"))["saved"]
    rows = []
    for item in frames:
        path = source / item["file"]
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {path}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        st = {}
        xy, desc = detect_and_describe_sift(gray, stages=st)
        n = len(st["xy"])
        counts = np.bincount(st["octave"], minlength=3)
        assert desc.shape == (len(xy), 128) and np.isfinite(desc).all()
        np.testing.assert_array_equal(xy, st["xy"][st["indices"]])
        np.testing.assert_allclose(np.linalg.norm(desc, axis=1), 1, atol=1e-12)
        assert (xy >= 0).all() and (xy < gray.shape[::-1]).all()
        rows.append([path.name, *counts, n, n-len(xy), len(xy)])
        print(f"{path.name}   octaves {counts}   detected {n}   descriptors {desc.shape}")
        plot_frame(bgr[:, :, ::-1], st, path.stem, figs / f"{path.stem}.png")

        # -1은 경계 또는 평탄한 영역으로 인해 기술자가 없는 검출점이다.
        desc_idx = np.full(n, -1, dtype=int)
        desc_idx[st["indices"]] = np.arange(len(xy))
        with (stats / f"{path.stem}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["x", "y", "sigma", "octave", "level", "dog", "descriptor_index"])
            writer.writerows(zip(*st["xy"].T, st["sigma"], st["octave"], st["level"],
                                 st["response"], desc_idx))
        del st

    with (stats / "set1_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "octave0", "octave1", "octave2", "detected", "skipped", "valid"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
