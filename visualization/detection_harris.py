import numpy as np
from matplotlib.figure import Figure
import cv2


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
