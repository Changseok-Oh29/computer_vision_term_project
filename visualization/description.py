"""Set 1 Harris → 강의 기본 SIFT. 실행은 python -m visualization.description"""

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.harris import detect_harris
from src.sift_descriptor import describe_sift, sample_window


def plot_example(bgr, xy, descriptors, stages, target):
    """첫 프레임의 한 특징점으로 강의 6의 각 단계를 보여준다."""
    # 기준 위치 부근의 점을 택해 위치 정렬과 방향 정렬을 함께 보여준다.
    j = np.argmin(np.sum((xy - [1085, 367])**2, axis=1))
    x, y = xy[j]
    theta = stages["angles_rad"][j]
    degrees = round(np.degrees(theta))
    mag, angle = sample_window(stages["ix"], stages["iy"], xy[j], theta)
    d = descriptors[j]
    navy, teal, orange = "#122e43", "#00776e", "#cf511b"
    fig = Figure(figsize=(14, 10.6), facecolor="#f5f8fa")
    fig.text(.045, .94, "From a Harris point to a SIFT descriptor", size=24, weight="bold", color=navy)
    fig.text(.045, .901, f"Set 1    /    frame_000.jpg    /    (x, y) = ({x:g}, {y:g})"
             f"    /    Dominant orientation {degrees}° clockwise from +x", size=13, color=teal)

    def panel(rect, title):
        ax = fig.add_axes(rect)
        ax.set_title(title, loc="left", color=navy, pad=12, fontsize=14, weight="bold")
        ax.tick_params(colors=navy, labelsize=10, length=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax

    ax = panel([.045, .566, .191, .251], "01   Harris point")
    ax.imshow(bgr[:, :, ::-1])
    ax.set(xlim=(x-36, x+36), ylim=(y+36, y-36))
    c, s = np.cos(theta), np.sin(theta)
    box = np.array([[-8, -8], [8, -8], [8, 8], [-8, 8]])
    ax.add_patch(Polygon(box @ np.array([[c, s], [-s, c]]) + xy[j],
                         fill=False, edgecolor="#ffde53", linewidth=2))
    ax.annotate("", (x+21*c, y+21*s), (x, y), arrowprops=dict(arrowstyle="->", color="#ffde53", lw=2))
    ax.set_axis_off()

    ax = panel([.293, .566, .306, .251], "02   Dominant orientation")
    angles = np.arange(36) * 10
    ax.bar(angles, stages["hist36"][j], width=8, color=np.where(angles == degrees, orange, teal))
    ax.set(xticks=np.arange(0, 360, 60), xlim=(-6, 356), xlabel="36 bins  /  10° per bin",
           ylabel="Gradient magnitude sum")

    ax = panel([.691, .566, .191, .251], "03   Aligned 16 × 16 grid")
    v, u = np.indices((16, 16))
    ax.quiver(u, v, mag*np.cos(angle), mag*np.sin(angle), angles="xy", scale_units="xy",
              scale=mag.max(), color=teal, width=.006)
    for line in np.arange(-.5, 16, 4):
        ax.axhline(line, color="#b5c7cd", lw=1)
        ax.axvline(line, color="#b5c7cd", lw=1)
    ax.set(xlim=(-.5, 15.5), ylim=(15.5, -.5), xticks=[], yticks=[])

    ax = panel([.045, .322, .91, .131], "04   Magnitude sums before normalization   /   16 cells × 8 bins")
    ax.imshow(stages["cells"][j].reshape(16, 8).T, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set(xticks=range(16), xticklabels=range(1, 17), yticks=[0, 2, 4, 6],
           yticklabels=["0°", "90°", "180°", "270°"])
    for line in np.arange(.5, 15, 1):
        ax.axvline(line, color="white", lw=1.3)

    ax = panel([.045, .085, .91, .14], f"05   128 components   /   L2 norm = {np.linalg.norm(d):.6f}")
    ax.bar(np.arange(128), d, color=teal, width=.84)
    for line in np.arange(7.5, 127, 8):
        ax.axvline(line, lw=.7, color="#c7d4dd")
    ax.set(xlim=(-.5, 127.5), xticks=np.arange(0, 128, 8), xlabel="Descriptor index")
    fig.savefig(target, dpi=155)


def main():
    source = ROOT / "data/frames/set1"
    output = ROOT / "results/pipeline/02_description/statistics"
    figures = ROOT / "results/pipeline/02_description"
    for folder in (output, figures):
        folder.mkdir(exist_ok=True, parents=True)
    frames = json.loads((source / "summary.json").read_text(encoding="utf-8"))["saved"]
    rows = []
    for frame in frames:
        path = source / frame["file"]
        bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Cannot decode {path}")
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, _ = detect_harris(gray)
        st = {}
        xy, d = describe_sift(gray, corners, stages=st)
        if len(d) == 0:
            raise ValueError(f"No valid descriptors for {path.name}")
        assert d.shape == (len(xy), 128) and np.isfinite(d).all()
        np.testing.assert_array_equal(xy, corners[st["indices"]])
        assert len(d) + sum(st["skipped"].values()) == len(corners)
        errors = np.abs(np.linalg.norm(d, axis=1) - 1)
        assert errors.max() < 1e-12
        row = dict(frame=path.name, harris=len(corners), **st["skipped"],
                   valid=len(d), dimension=d.shape[1], max_norm_error=float(errors.max()))
        rows.append(row)
        print(f"{path.name}  Harris {len(corners)}  skipped {st['skipped']}  "
              f"hist {st['hist36'].shape}  cells {st['cells'].shape}  "
              f"descriptors {d.shape}  max norm error {errors.max():.2e}")
        if path.name == "frame_000.jpg":
            plot_example(bgr, xy, d, st, figures / "set1_example.png")

    with (output / "set1_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
