"""공통 캔버스에서 각 프레임이 차지하는 영역을 표시한다."""
import numpy as np
from matplotlib.figure import Figure


def overview(result, target):
    n = len(result.masks)
    rows = (n + 1) // 2
    fig = Figure(figsize=(14, 3.6*rows + .7), facecolor="#f4f7f9")
    axes = fig.subplots(rows, 2, squeeze=False)
    fig.subplots_adjust(top=1-.8/fig.get_figheight(), left=.03, right=.97, bottom=.035,
                        wspace=.06, hspace=.18)
    fig.suptitle(f"{result.name}   /   Warped layers   /   Reference {result.reference:03}",
                 x=.03, ha="left", fontsize=18, weight="bold", color="#142e42")
    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i >= n:
            continue
        mask = result.masks[i]
        step = max(1, mask.shape[1] // 1400, mask.shape[0] // 900)
        rgb = result.warped[i][::step, ::step, ::-1]
        valid = mask[::step, ::step]
        ax.imshow(np.where(valid[..., None], rgb, np.uint8([211, 222, 230])))
        ax.set_title(f"Frame {i:03}    /    {mask.sum():,} valid pixels",
                     loc="left", color="#142e42", weight="bold")
    fig.savefig(target, dpi=130)
    fig.clear()
