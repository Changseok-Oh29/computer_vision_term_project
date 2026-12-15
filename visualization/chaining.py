import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from src.homography import project_points


COLORS = ["#1265ad", "#c45524", "#007f68", "#8048ad", "#b62f64", "#5f7521"]
INK, GRAY = "#142e42", "#476276"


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
        y = .477-r*.398 if len(records) == 2 else .27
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
