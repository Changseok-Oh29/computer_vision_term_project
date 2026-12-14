"""Set 1의 저장된 RANSAC 결과로 프레임 배치를 그린다.

python -m visualization.chaining
python -m visualization.chaining --reference 2
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.chaining import chain_homographies, compute_canvas
from src.homography import project_points

RESULTS = ROOT / "results"
COLORS = ["#1265ad", "#c45524", "#007f68", "#8048ad", "#b62f64", "#5f7521"]
INK, GRAY = "#142e42", "#476276"


def layout(name, frames, reference):
    shapes = [(f["height"], f["width"]) for f in frames]
    pairs = []
    for i in range(len(frames) - 1):
        key = f"{i:03}_{i+1:03}"
        path = RESULTS / "pipeline/04_ransac/statistics" / f"{name.lower()}_{key}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["row"]["pair"] != key or record["row"]["detector"] != name:
            raise ValueError(f"Mismatched pair metadata in {path}")
        pairs.append(np.asarray(record["H"], dtype=float))

    G = chain_homographies(pairs, reference)
    canvas = compute_canvas(shapes, G)
    # 같은 좌표를 인접 H부터 차례로 옮긴 값과 합성 행렬로 한 번에 옮긴 값을 비교한다.
    discrepancy = 0.
    for i, (h, w) in enumerate(shapes):
        points = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1], [(w-1)/2, (h-1)/2]])
        direct = project_points(points, canvas.homographies[i])
        sequential = points
        for j in range(i, reference):
            sequential = project_points(sequential, pairs[j])
        for j in range(i-1, reference-1, -1):
            sequential = project_points(sequential, np.linalg.inv(pairs[j]))
        sequential += canvas.translation[:2, 2]
        np.testing.assert_allclose(direct, sequential, rtol=0, atol=1e-7)
        np.testing.assert_allclose(direct[:4], canvas.corners[i], rtol=0, atol=1e-7)
        discrepancy = max(discrepancy, float(np.max(np.abs(direct-sequential))))
    if np.any(canvas.corners < -1e-7) or np.any(canvas.corners > [canvas.width-1+1e-7, canvas.height-1+1e-7]):
        raise ValueError("Some corners fall outside the canvas")

    return dict(detector=name, reference=reference, width=canvas.width, height=canvas.height,
                frames=[f["file"] for f in frames], shapes=shapes,
                translation=canvas.translation.tolist(), to_reference=G.tolist(),
                to_canvas=canvas.homographies.tolist(), corners=canvas.corners.tolist(),
                max_composition_difference_px=discrepancy)


def check_inliers(records, target):
    """기존 인라이어의 좌표를 각각 캔버스로 변환해 두 위치 사이 거리를 점검한다."""
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["detector", "reference", "pair", "inliers", "median_px", "mean_px", "max_px"])
        for record in records:
            name = record["detector"]
            transforms = record["to_canvas"]
            for i, (a, b) in enumerate(zip(transforms, transforms[1:])):
                key = f"{i:03}_{i+1:03}"
                path = RESULTS / "pipeline/04_ransac/statistics" / f"{name.lower()}_{key}.csv"
                with path.open(encoding="utf-8", newline="") as f:
                    rows = [[float(r[col]) for col in ("x", "y", "u", "v")]
                            for r in csv.DictReader(f) if r["inlier"] == "1"]
                if not rows:
                    raise ValueError(f"No saved inliers for {path}")
                xy = np.asarray(rows)
                p = project_points(xy[:, :2], a)
                q = project_points(xy[:, 2:], b)
                distance = np.linalg.norm(p - q, axis=1)
                writer.writerow([name, record["reference"], key, len(xy),
                                 np.median(distance), distance.mean(), distance.max()])


def draw_panel(ax, record, zoom):
    corners = np.array(record["corners"])
    ref = record["reference"]
    width, height = record["width"], record["height"]
    ax.set_aspect("equal")
    ax.set_facecolor("#e7edf1")
    if zoom:
        anchor = corners[ref, 0]
        h, w = record["shapes"][ref]
        ax.set_xlim(anchor[0] - w, anchor[0] + 1.5*w)
        ax.set_ylim(anchor[1] + 1.5*h, anchor[1] - .5*h)
    else:
        ax.set_xlim(-.02*width, 1.02*width)
        ax.set_ylim(1.04*height, -.04*height)
    ax.add_patch(Rectangle((0, 0), width-1, height-1, fc="white", ec="#8299ab", lw=1))
    for i, pts in enumerate(corners):
        col = COLORS[i % len(COLORS)]
        ax.add_patch(Polygon(pts, fc=col, ec="none", alpha=.115))
        if not zoom:
            # 등간격 세로선을 변환해 평면 투영에 의한 가로 늘어남을 표시한다.
            h, w = record["shapes"][i]
            for x in np.linspace(0, w-1, 9)[1:-1]:
                line = project_points([[x, 0], [x, h-1]], record["to_canvas"][i])
                ax.plot(*line.T, lw=.65, color=col, alpha=.48)
        border = np.vstack((pts, pts[0]))
        ax.plot(*border.T, color=col, lw=2.3 if i == ref else 1.65,
                ls="-" if i == ref or i % 2 == 0 else "--", zorder=4)
        ax.scatter(*pts.T, color=col, edgecolors="white", linewidths=.65, s=26, zorder=5)
    x, y = corners[ref, 0]
    ax.plot(x, y, "+", markersize=12, color=INK, markeredgewidth=2, zorder=8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot(records, target):
    ref = records[0]["reference"]
    fig = Figure(figsize=(14, 10.5), facecolor="#f7f9fb")
    fig.text(.04, .945, f"낙산 성곽   /   프레임 {ref:03} 기준 배치", color=INK, weight="bold", size=22)
    fig.text(.04, .904, "왼쪽은 전체 캔버스, 오른쪽은 기준 프레임 주변의 확대도입니다.  + 기호는 기준 프레임의 왼쪽 위 모서리입니다.",
             color=GRAY, size=12)
    count = len(records[0]["frames"])
    if count > 6:
        fig.text(.04, .858, f"총 {count}장   /   기준 {ref:03}   /   색상은 6장마다 반복", color=GRAY, size=12)
    for i in range(count if count <= 6 else 0):
        x = .04 + i*.146
        col = COLORS[i % len(COLORS)]
        fig.text(x, .858, f"■  {i:03}" + ("  기준" if i == ref else ""),
                 size=13, weight="bold", color=col)
    for r, record in enumerate(records):
        y = .477-r*.398
        w, h = record["width"], record["height"]
        dx, dy = np.array(record["translation"])[:2, 2].astype(int)
        fig.text(.04, y+.308, record["detector"], color=INK, size=17, weight="bold")
        fig.text(.162, y+.309, f"{w:,} × {h:,} px", color=INK, size=14)
        fig.text(.405, y+.309, f"평행이동  ({dx:+,}, {dy:+,})", color=GRAY, size=12)
        fig.text(.63, y+.309, "중첩 영역 확대", color=INK, size=13, weight="bold")
        draw_panel(fig.add_axes([.04, y, .565, .29]), record, False)
        draw_panel(fig.add_axes([.63, y, .33, .29]), record, True)
    fig.text(.04, .03, "세로선은 각 원본의 너비를 8등분한 선입니다. 간격이 넓어질수록 가로로 더 늘어난 영역입니다. 흰색은 프레임 밖입니다.",
             size=11, color=GRAY)
    fig.savefig(target, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=int, help="0부터 시작하는 기준 프레임 번호 (기본 N // 2)")
    args = parser.parse_args()
    source = ROOT / "data/frames/set1/summary.json"
    frames = json.loads(source.read_text(encoding="utf-8"))["saved"]
    ref = len(frames)//2 if args.reference is None else args.reference
    if not 0 <= ref < len(frames):
        parser.error(f"reference must be in [0, {len(frames)-1}]")
    records = [layout(name, frames, ref) for name in ("Harris", "SIFT")]
    key = f"set1_ref_{ref:03}"
    stats = RESULTS / "pipeline/05_chaining/statistics"
    figs = RESULTS / "pipeline/05_chaining"
    for folder in (stats, figs):
        folder.mkdir(parents=True, exist_ok=True)
    (stats / f"{key}.json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    with (stats / f"{key}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["detector", "reference", "width", "height", "tx", "ty",
                         "frame", "corner", "canvas_x", "canvas_y"])
        for rec in records:
            tx, ty = np.array(rec["translation"])[:2, 2]
            print(rec["detector"], rec["width"], "x", rec["height"], "shift", tx, ty,
                  "max composition difference", rec["max_composition_difference_px"])
            for i, points in enumerate(rec["corners"]):
                for corner, xy in zip(["TL", "TR", "BR", "BL"], points):
                    writer.writerow([rec["detector"], ref, rec["width"], rec["height"],
                                     tx, ty, i, corner, *xy])
    check_inliers(records, stats / f"{key}_inliers.csv")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic") if f in fonts), "sans-serif")
    with rc_context({"font.family": family}):
        plot(records, figs / f"{key}.png")
    print(figs / f"{key}.png")


if __name__ == "__main__":
    main()
