"""E2 report graphics. All counts use the full data, lines show a reproducible subset."""
from matplotlib.figure import Figure
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter
import numpy as np

INK = "#142c40"
MUTED = "#455b6e"
GREEN, RED = "#48ff99", "#ff534e"
TEAL, RUST = "#00776e", "#aa491f"


def plot_matches(path, first, second, panels):
    fig = Figure(figsize=(10.5, 4.7), facecolor="white")
    canvas = np.concatenate([first, second], axis=1)[:, :, ::-1]
    shift = first.shape[1]
    key = panels[0][0]["pair"].replace("_", " → ")
    fig.text(.01, .935, f"Set 1   /   {key}", fontsize=14, weight="bold", color=INK)
    fig.text(.335, .936, f"Up to {max(len(panel[1]) for panel in panels)} lines per panel", fontsize=11, color=MUTED)
    for x, c, name, style in [(.668, GREEN, "Inlier", "-"), (.823, RED, "Outlier", "--")]:
        key_ax = fig.add_axes([x, .926, .042, .052])
        key_ax.set_axis_off()
        for color, weight in [(INK, 4), (c, 2)]:
            key_ax.plot([0, 1], [.5, .5], color=color, lw=weight, ls=style)
        fig.text(x+.05, .936, name, fontsize=11.5, color=INK)
    for idx, (row, src, dst, ok) in enumerate(panels):
        x, y = .01 + (idx%2)*.502, .504 - (idx//2)*.425
        ax = fig.add_axes([x, y, .478, .302])
        ax.set_axis_off()
        ax.imshow(canvas, interpolation="antialiased")
        ax.axvline(shift-.5, color="white", lw=1.1)
        lines = np.stack((src, dst + [shift, 0]), axis=1)
        for mask, color, style, marker in [(ok, GREEN, "solid", "o"),
                                            (~ok, RED, (0, (5, 2)), "s")]:
            if not mask.any():
                continue
            segments = lines[mask]
            for c, w in [("#0a1620", 2.15), (color, 1.15)]:
                ax.add_collection(LineCollection(segments, colors=c, linewidths=w, linestyles=style))
            points = segments.reshape(-1, 2)
            ax.scatter(*points.T, s=10, c=color, edgecolors=INK, linewidths=.5,
                       marker=marker, zorder=4)
        fig.text(x, y+.322, "Ratio " + row["ratio"], fontsize=12, color=INK, weight="bold")
        fig.text(x+.478, y+.322, f"{row['inliers']:,} / {row['matches']:,} inliers   "
                 f"({row['inlier_ratio']:.1%})", fontsize=11.5, ha="right", color=INK)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.055)


def plot_summary(path, rows):
    fig = Figure(figsize=(11, 3.4), facecolor="white")
    labels = [row["ratio"] for row in rows]
    xs = np.arange(len(labels))
    for i, title in enumerate(["Matches and inliers", "Inlier ratio (%)", "Mean N₉₉ (log scale)"]):
        ax = fig.add_axes([.055+i*.335, .18, .262, .64])
        ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=16)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d9e2e7", linewidth=.8)
        ax.set_axisbelow(True)
        ax.set_xticks(xs, labels)
        ax.tick_params(length=0, labelsize=10, labelcolor=INK, pad=5)
        ax.set_xlabel("Ratio threshold", fontsize=10, color=MUTED)
        if i == 0:
            ax.bar(xs, [r["matches"] for r in rows], width=.63, color="#aec5db")
            ax.bar(xs, [r["inliers"] for r in rows], width=.63, color=TEAL)
            ax.legend(["All matches", "Inliers"], loc="upper right", fontsize=9.5,
                      frameon=False, handlelength=1.15, borderaxespad=.2)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        elif i == 1:
            ax.set_ylim(0, 109)
            vals = [r["inlier_ratio"]*100 for r in rows]
            ax.bar(xs, vals, width=.63, color=TEAL)
            for x, val in zip(xs, vals):
                ax.text(x, val+3, f"{val:.1f}%", ha="center", fontsize=10, color=INK)
        else:
            vals = [r["mean_n99"] for r in rows]
            ax.set_yscale("log")
            top = max(v or 1 for v in vals)
            ax.set_ylim(.7, top*5)
            ax.set_xlim(-.72, len(xs)-.52)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.tick_params(which="minor", length=0)
            ax.set_xlabel("Ratio threshold   ·   99% confidence", fontsize=10, color=MUTED)
            for x, val in zip(xs, vals):
                if val is None:
                    ax.text(x, 1, "N/A", ha="center", color=MUTED)
                    continue
                ax.vlines(x, 1, val, color="#e5b29c", lw=3)
                ax.scatter(x, val, s=60, color=RUST, zorder=3)
                ax.annotate(f"{val:,.1f}", (x, val), xytext=(0, 9),
                            textcoords="offset points", ha="center", color=INK, fontsize=10)
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.09)


def plot_table(path, rows):
    fig = Figure(figsize=(10, 2.25), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.axhspan(4, 5, color=INK)
    columns = [.025, .29, .45, .63, .812, .976]
    for i, row in enumerate([None]+rows):
        if i and i % 2 == 0:
            ax.axhspan(4-i, 5-i, color="#eef4f7")
        if row is None:
            values = ["Ratio", "Matches", "Inliers", "Outliers", "Inlier ratio", "Mean N₉₉"]
        else:
            values = [row["ratio"], f"{row['matches']:,}", f"{row['inliers']:,}",
                      f"{row['outliers']:,}", f"{row['inlier_ratio']:.2%}",
                      f"{row['mean_n99']:,.1f}" if row["mean_n99"] is not None else "N/A"]
        for j, (x, val) in enumerate(zip(columns, values)):
            ax.text(x, 4.5-i, val, ha="right" if j else "left", va="center",
                    fontsize=12, color=INK if i else "white", weight="normal" if i and j else "bold")
    ax.axhline(0, color=INK, lw=2)
    fig.savefig(path, dpi=320)
