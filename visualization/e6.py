"""Report panels for the two matched Set 1 crops. No smoothing or sharpening."""
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK = "#142f43"
TEAL = "#006b70"


def label(row):
    return "Whole overlap" if row["band"] == "whole" else row["band"] + " px"


def draw_table(path, rows):
    fig = Figure(figsize=(10.8, 2.32), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 6)
    ax.axhspan(5, 6, color=INK)
    for y in [1, 3]:
        ax.axhspan(y, y+1, color="#edf4f6")
    lines = [["Band width", "A   Seam step", "B   Neighbor difference"]]
    lines += [[label(r), f"{r['seam_step_A']:.2f}",
               f"{r['neighbor_diff_B']:.2f}"] for r in rows]
    for i, cells in enumerate(lines):
        for x, align, cell in zip([.02, .48, .97], ["left", "right", "right"], cells):
            ax.text(x, 5.5-i, cell, va="center", ha=align, fontsize=12.2,
                    color=INK if i else "white", weight="normal" if i else "bold")
    ax.axhline(0, color=INK, lw=2)
    fig.savefig(path, dpi=300)


def draw_results(out, rows, panels, panorama, patches):
    draw_table(out/"tables/report.png", rows)
    # Each 120 x 72 patch is shown at exactly 5x by nearest-neighbor display.
    width, height = 3360, 848
    fig = Figure(figsize=(width/300, height/300), facecolor="white")
    for j, title in enumerate(["Shadow", "Stone"]):
        y = (565-378*j)/height
        fig.text(.037, y+.034, "AB"[j], color=TEAL, weight="bold",
                 fontsize=17, ha="center", va="center")
        fig.text(.037, y-.055, title, color=INK, fontsize=11.5,
                 ha="center", va="center")
    for i, (row, pair) in enumerate(zip(rows, panels, strict=True)):
        x = 276+616*i
        fig.text((x+300)/width, .935, label(row), color=INK, weight="bold",
                 ha="center", va="center", fontsize=13.5)
        for j, bgr in enumerate(pair):
            ax = fig.add_axes([x/width, (386-378*j)/height, 600/width, 360/height])
            ax.imshow(bgr[..., ::-1], interpolation="nearest")
            ax.set_axis_off()
    fig.savefig(out/"figures/comparison.png", dpi=300)

    fig = Figure(figsize=(11, 4.3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(panorama[..., ::-1])
    ax.set_axis_off()
    for (name, (x, y, w, h)), offset in zip(patches.items(), [-64, 64]):
        ax.add_patch(Rectangle((x-.5, y-.5), w, h, ec="#ff3b22", lw=1.5, fill=False))
        ax.annotate(name, xy=(x, y+h/2), xytext=(x-235, y+h/2+offset),
                    color="white", fontsize=11, ha="center", va="center", weight="bold",
                    bbox=dict(boxstyle="circle", fc=INK, ec="white"),
                    arrowprops=dict(arrowstyle="-", lw=1.6, color="#ff3b22"))
    fig.savefig(out/"figures/location.png", dpi=210)
