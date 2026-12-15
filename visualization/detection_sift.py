import numpy as np
from matplotlib.figure import Figure
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Rectangle


def plot_frame(rgb, st, name, target):
    """원본 좌표 위에 전체 검출점을 그리고 같은 구역을 옥타브별로 확대한다."""
    xy, sigma, octave = st["xy"], st["sigma"], st["octave"]
    colors = ["#00f8ff", "#ffdc38", "#ff6ba5"]
    fig = Figure(figsize=(13, 11.8), facecolor="#102333")
    fig.text(.043, .948, f"SIFT keypoints    /    {name}", size=21, color="white", weight="bold")
    fig.text(.043, .914, f"{len(xy):,} detected"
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
