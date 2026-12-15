import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon


def plot_example(bgr, example, target, name, set_id):
    """실제 기술자의 표본과 방향 분포를 한 점에서 보여준다."""
    xy = example["xy"]
    x, y = xy
    theta = example["angle"]
    degrees = round(np.degrees(theta))
    mag, angle = example["patch"]
    d = example["vector"]
    navy, teal, orange = "#122e43", "#00776e", "#cf511b"
    fig = Figure(figsize=(14, 10.6), facecolor="#f5f8fa")
    fig.text(.045, .94, f"From a {name} point to a SIFT descriptor", size=24, weight="bold", color=navy)
    fig.text(.045, .901, f"Set {set_id}    /    frame_000.jpg    /    (x, y) = ({x:g}, {y:g})"
             f"    /    Dominant orientation {degrees}° clockwise from +x", size=13, color=teal)

    def panel(rect, title):
        ax = fig.add_axes(rect)
        ax.set_title(title, loc="left", color=navy, pad=12, fontsize=14, weight="bold")
        ax.tick_params(colors=navy, labelsize=10, length=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax

    ax = panel([.045, .566, .191, .251], f"01   {name} point")
    ax.imshow(bgr[:, :, ::-1])
    ax.set(xlim=(x-36, x+36), ylim=(y+36, y-36))
    c, s = np.cos(theta), np.sin(theta)
    box = np.array([[-8, -8], [8, -8], [8, 8], [-8, 8]])
    ax.add_patch(Polygon(example["spacing"] * box @ np.array([[c, s], [-s, c]]) + xy,
                         fill=False, edgecolor="#ffde53", linewidth=2))
    ax.annotate("", (x+21*c, y+21*s), (x, y), arrowprops=dict(arrowstyle="->", color="#ffde53", lw=2))
    ax.set_axis_off()

    ax = panel([.293, .566, .306, .251], "02   Dominant orientation")
    angles = np.arange(36) * 10
    ax.bar(angles, example["hist36"], width=8, color=np.where(angles == degrees, orange, teal))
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
    ax.imshow(example["cells"].reshape(16, 8).T, aspect="auto", cmap="Blues", interpolation="nearest")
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
