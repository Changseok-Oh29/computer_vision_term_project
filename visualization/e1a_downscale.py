"""Figures for E1a B. Display every accepted match at its original image position."""
from matplotlib.figure import Figure
from matplotlib import patheffects
import numpy as np

INK = "#142c40"
MUTED = "#486176"
COLORS = {"harris": "#ad4e20", "sift": "#007a77"}
NAMES = {"harris": "Harris", "sift": "SIFT"}


def plot_summary(rows, path):
    fig = Figure(figsize=(12, 5.3), facecolor="#f6f8fa")
    fig.text(.055, .915, "Scale change and matching accuracy", color=INK,
             weight="bold", fontsize=20)
    fig.text(.055, .85, "Set 1    /    Frame 000    •    Original to downscaled copy    •    "
             "Ratio < 0.75    •    Error < 2 px in the copy", fontsize=11, color=MUTED)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.065, bottom=.16, top=.715, right=.97, wspace=.23)
    factors = list(dict.fromkeys(r["factor"] for r in rows))
    x = np.arange(len(factors))
    for ax, column, title in zip(axes, ("correct", "precision"),
                                 ("Correct matches", "Precision among accepted matches")):
        ax.set_title(title, color=INK, weight="bold", loc="left", pad=14)
        ax.set_facecolor("#f6f8fa")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d0dae1", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=MUTED, pad=6)
        for i, d in enumerate(COLORS):
            values = [r[column] for r in rows if r["detector"] == d]
            heights = [0 if v is None else v for v in values]
            bars = ax.bar(x + (i-.5)*.34, heights, width=.31, color=COLORS[d], label=NAMES[d])
            texts = ["n/a" if v is None else f"{v:.1%}" if column == "precision"
                     else f"{v:,}" for v in values]
            ax.bar_label(bars, labels=texts, padding=4, weight="bold", color=COLORS[d], size=10)
        ax.set_xticks(x, [f"{v:g}×" for v in factors], fontsize=11)
        if column == "precision":
            ax.set_ylim(0, 1.06)
            ax.set_yticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
        else:
            ax.set_ylim(0, max(1, max(r[column] for r in rows)*1.15))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.982, .975), frameon=False, ncols=2, labelcolor=INK)
    fig.text(.5, .035, "Downscaling factor", ha="center", color=MUTED)
    fig.savefig(path, dpi=170)
    fig.clear()


def plot_positions(rows, panels, gray, path):
    fig = Figure(figsize=(13, 12.8), facecolor="#101f2b")
    fig.text(.038, .954, "Where did the matches start?", weight="bold", color="white", size=20)
    fig.text(.038, .923, "Set 1    /    Frame 000    •    All accepted matches shown on the original",
             color="#bed0db", size=11)
    fig.text(.72, .951, "○  Correct", color="#40ffd3", size=13, weight="bold")
    fig.text(.84, .951, "×  Incorrect", color="#ff8773", size=13, weight="bold")
    axes = fig.subplots(len(rows)//2, 2, squeeze=False)
    fig.subplots_adjust(left=.038, right=.962, bottom=.03, top=.875, hspace=.21, wspace=.045)
    edge = [patheffects.withStroke(linewidth=2.8, foreground="#081823")]
    for ax, row, (xy, ok, *_) in zip(axes.flat, rows, panels, strict=True):
        ax.imshow(gray, cmap="gray", vmin=0, vmax=295)
        ax.set_axis_off()
        ax.set_title(f"{NAMES[row['detector']]}    /    {row['factor']:g}×      "
                     f"{row['correct']} correct    ·    {row['incorrect']} incorrect",
                     loc="left", fontsize=12, color="white", weight="bold", pad=8)
        for mask, marker, color, size in [(ok, "o", "#40ffd3", 4.5), (~ok, "x", "#ff8773", 5.5)]:
            ax.plot(*xy[mask].T, ls="none", marker=marker, markersize=size, color=color,
                    markerfacecolor="none", markeredgewidth=1.2, path_effects=edge)
    fig.savefig(path, dpi=150)
    fig.clear()


def plot_repeated(rows, panels, gray, path):
    """For each detector show the destination descriptor selected most often."""
    indices = [max((i for i, r in enumerate(rows) if r["detector"] == d),
                   key=lambda i: rows[i]["selections"]) for d in COLORS]
    if any(not rows[i]["selections"] for i in indices):
        return
    fig = Figure(figsize=(13, 9.6), facecolor="#101f2b")
    fig.text(.04, .94, "Multiple queries selected the same target", size=19,
             weight="bold", color="white")
    fig.text(.04, .905, "Most frequent target per detector across the three factors"
             "    •    Original on the left, downscaled copy on the right", size=11, color="#bed0db")
    fig.text(.756, .94, "○  Correct", color="#40ffd3", size=12, weight="bold")
    fig.text(.859, .94, "×  Incorrect", color="#ff8773", size=12, weight="bold")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(top=.845, bottom=.045, left=.04, right=.96, wspace=.055, hspace=.27)
    edge = [patheffects.withStroke(linewidth=3.2, foreground="#081823")]
    for (left, right), i in zip(axes, indices):
        row = rows[i]
        xy, ok, small, dest, mask = panels[i]
        x, y = dest[mask][0]
        for ax, img in ((left, gray), (right, small)):
            ax.imshow(img, cmap="gray", vmin=0, vmax=285)
            ax.set_axis_off()
        for valid, marker, color in [(False, "x", "#ff8773"), (True, "o", "#40ffd3")]:
            left.plot(*xy[mask & (ok == valid)].T, ls="none", marker=marker, markersize=7,
                      markerfacecolor="none", markeredgewidth=1.6, color=color, path_effects=edge)
        right.plot(x, y, "o", markerfacecolor="none", markeredgewidth=2,
                   markersize=15, color="#ffe859", path_effects=edge)
        left.set_title(f"{NAMES[row['detector']]}   /   {row['factor']:g}×     "
                       f"{row['selections']} of {row['matches']} matches", loc="left",
                       fontsize=12, color="white", weight="bold", pad=9)
        right.set_title(f"Target ({x:g}, {y:g})    /    {row['wrong_at_target']} incorrect",
                        loc="left", fontsize=12, color="white", weight="bold", pad=9)
    fig.savefig(path, dpi=145)
    fig.clear()


def plot_report_positions(rows, panels, gray, path):
    """Show accepted matches on a common original image at Word page width."""
    width, height = 170, 77
    fig = Figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    factors = sorted({row["factor"] for row in rows})
    left, gap = 7, 1.4
    w = (width - left - len(factors) * gap) / len(factors)
    h = w * gray.shape[0] / gray.shape[1]
    styles = [(True, "o", "#51ffbc", 2.15), (False, "x", "#ff5837", 2.75)]

    def label(x, y, text, **kwargs):
        fig.text(x / width, y / height, text, color=INK, va="center", **kwargs)

    label(1, 73, "Original frame 000", fontsize=9, weight="bold")
    label(47, 73, "Error in downscaled copy", fontsize=8, weight="bold")
    for x, (correct, marker, color, _) in zip((92, 129), styles, strict=True):
        key = fig.add_axes([(x - 2) / width, 71 / height, 4 / width, 4 / height])
        key.set_axis_off()
        for edge, lw in [(INK, 2.3), (color, 1.35)]:
            key.plot(.5, .5, marker=marker, ms=6, mec=edge, mew=lw, mfc="none")
        label(x + 3, 73, "Correct (< 2 px)" if correct else "Incorrect (≥ 2 px)", fontsize=8)
    for i, factor in enumerate(factors):
        label(left + i * (w + gap) + w / 2, 65, f"{factor:g}× downscale",
              ha="center", fontsize=8.5, weight="bold")
    for j, name in enumerate(("sift", "harris")):
        label(3, 1 + j * (h + gap) + h / 2, NAMES[name], rotation=90,
              ha="center", fontsize=9, weight="bold")
    for row, (xy, ok, *_) in zip(rows, panels, strict=True):
        x = left + factors.index(row["factor"]) * (w + gap)
        y = 1 + (row["detector"] == "harris") * (h + gap)
        ax = fig.add_axes([x / width, y / height, w / width, h / height])
        ax.set_axis_off()
        ax.imshow(gray, cmap="gray", vmin=0, vmax=285, interpolation="nearest")
        ax.set_autoscale_on(False)
        for correct, marker, color, size in styles:
            points = xy[ok == correct]
            for edge, lw in [(INK, 1.23), (color, .68)]:
                ax.plot(*points.T, linestyle="none", marker=marker, ms=size,
                        mec=edge, mew=lw, mfc="none")
    fig.savefig(path, dpi=600)


def plot_downscaled(rows, panels, gray, folder):
    plot_summary(rows, folder / "comparison.png")
    plot_positions(rows, panels, gray, folder / "positions.png")
    plot_repeated(rows, panels, gray, folder / "repeated.png")
    plot_report_positions(rows, panels, gray, folder / "positions_report.png")
