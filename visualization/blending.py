import numpy as np
from matplotlib.figure import Figure
import cv2
from matplotlib.colors import ListedColormap
from src.blending import compute_alpha_map


INK, GRAY, PAPER = "#142e42", "#466278", "#edf1f4"


def overview(name, masks, rgba, target, set_id, ref):
    """첫 병합의 실제 겹침과 가중치를 같은 범위로 잘라 보여 준다."""
    a, b = masks[:2]
    area = a | b
    rows = np.flatnonzero(area.any(axis=1))
    cols = np.flatnonzero(area.any(axis=0))
    region = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    categories = a[region].astype(np.uint8) + 2*b[region]
    alpha = compute_alpha_map(a[region], b[region])
    alpha = np.ma.masked_where(~area[region], alpha)
    fig = Figure(figsize=(12, 10.5))
    fig.text(.04, .947, f"낙산 성곽   /   {name}   /   기준 {ref:03}", size=21, color=INK, weight="bold")
    fig.text(.04, .908, f"Set {set_id}    ·    역방향 워핑과 양선형 보간    ·    중첩 영역 전체에서 선형 혼합",
             size=12, color=GRAY)
    fig.text(.04, .848, "①  000과 001의 유효 영역", size=14, color=INK, weight="bold")
    fig.text(.52, .848, "②  첫 병합에서 000의 가중치 α", size=14, color=INK, weight="bold")

    def panel(rect):
        ax = fig.add_axes(rect)
        ax.set_facecolor(PAPER)
        ax.set_xticks([])
        ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        return ax

    colors = [PAPER, "#125994", "#bd581a", "#087866"]
    panel([.04, .582, .44, .25]).imshow(categories, cmap=ListedColormap(colors),
                                         vmin=0, vmax=3, interpolation="nearest")
    for x, k, label in ((.04, 1, "000만 유효"), (.186, 3, "두 장 겹침"), (.33, 2, "001만 유효")):
        fig.text(x, .549, "■ " + label, size=11.5, color=colors[k])
    panel([.52, .582, .44, .25]).imshow(alpha, cmap="gray", vmin=0, vmax=1)
    fig.text(.52, .549, "흰색  1  (000)", size=11.5, color=GRAY)
    fig.text(.74, .549, "회색  0.5", size=11.5, ha="center", color=GRAY)
    fig.text(.96, .549, "검은색  0  (001)", size=11.5, ha="right", color=GRAY)
    fig.text(.04, .486, f"③  {len(masks)}장을 차례로 혼합한 결과", size=14, color=INK, weight="bold")
    h, w = rgba.shape[:2]
    fig.text(.96, .486, f"{w:,} × {h:,} px", size=12, color=GRAY, ha="right")
    panel([.04, .05, .92, .418]).imshow(cv2.cvtColor(rgba[::2, ::2], cv2.COLOR_BGRA2RGBA))
    fig.savefig(target, dpi=160)
    fig.clear()
