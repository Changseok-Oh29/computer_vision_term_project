"""Compact report graphics for the ten paired RANSAC runs."""
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter, MaxNLocator
import numpy as np

INK = "#112e43"
COLORS = ("#a94421", "#00766e", "#34549c")
MARKERS = ("o", "s", "^")


def report_table(path, grid, steps, taus):
    fig = Figure(figsize=(9.6, 1.66))
    ax = fig.add_axes([0,0,1,1])
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,4)
    ax.axhspan(3,4,color=INK)
    ax.axhspan(1,2,color="#edf3f6")
    rows = [["Iterations", *(f"τ = {t} px" for t in taus)]]
    for n in steps:
        cells = [grid[n,t] for t in taus]
        rows.append([str(n), *(f"{r['mean_inliers']:,.1f}  ({r['variance']:,.2f})" for r in cells)])
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            ax.text([.091,.323,.594,.862][j],3.5-i,value,ha="center",va="center",
                    fontsize=13, color=INK if i else "white", weight="bold" if not i or not j else "normal")
    ax.axhline(0,color=INK,lw=2)
    fig.savefig(path,dpi=320)


def style(ax, steps):
    ax.set_xticks(range(len(steps)), labels=steps)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#d5dfe5",lw=.85)
    ax.tick_params(length=0, pad=5, colors=INK, labelsize=11)
    ax.spines[:].set_visible(False)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Iterations", color=INK, fontsize=11)


def metrics(path, grid, steps, taus):
    fig = Figure(figsize=(10, 3.04))
    for i, (metric, title) in enumerate([("mean_inliers","Mean inlier count"),
                                         ("variance","Variance of inlier count")]):
        ax = fig.add_axes([.085+.50*i,.20,.388,.545])
        style(ax, steps)
        ax.set_title(title, fontsize=12, weight="bold", color=INK, pad=8)
        ax.set_xlim(-.14,2.14)
        top = max(r[metric] for r in grid.values())
        ax.set_ylim(-top*.045, max(top*1.12,1))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        for j, t in enumerate(taus):
            ax.plot(range(len(steps)), [grid[n,t][metric] for n in steps],
                    color=COLORS[j], marker=MARKERS[j], markersize=7, lw=2,
                    label=f"τ = {t} px", linestyle=["-","--",":"][j])
        if not i:
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False,
                       ncols=3, fontsize=11, borderaxespad=.1)
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.075)


def spread(path, grid, runs, steps, taus):
    # Horizontal offsets mark seeds in order. All panels cover the same vertical range.
    fig = Figure(figsize=(10.5, 3.02))
    ranges = []
    for t in taus:
        v = [r["total"] for r in runs if r["tau_px"] == t]
        ranges.append((min(v),max(v)))
    span = max(1,max(hi-lo for lo,hi in ranges))*1.14
    for i, t in enumerate(taus):
        ax = fig.add_axes([.077+.327*i,.21,.253,.613])
        style(ax, steps)
        ax.set_title(f"τ = {t} px", color=COLORS[i], fontsize=13, weight="bold",pad=9)
        mid = sum(ranges[i])/2
        ax.set_ylim(mid-span/2,mid+span/2)
        ax.set_xlim(-.45,2.45)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        if i==0:
            ax.set_ylabel("Inliers",color=INK, fontsize=11)
        for j,n in enumerate(steps):
            values = [r["total"] for r in runs if r["tau_px"]==t and r["iterations"]==n]
            ax.scatter(j+np.linspace(-.28,.28,len(values)), values, s=24, color=COLORS[i],
                       edgecolors="white",linewidth=.5,zorder=3)
            ax.hlines(grid[n,t]["mean_inliers"],j-.35,j+.35,lw=1.8,color=INK,zorder=2)
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.08)


def draw_results(out, summary, runs):
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    grid = {(r["iterations"],r["tau_px"]):r for r in summary}
    steps = sorted({n for n,t in grid})
    taus = sorted({t for n,t in grid})
    report_table(out/"tables/report.png",grid,steps,taus)
    metrics(folder/"metrics.png",grid,steps,taus)
    spread(folder/"runs.png",grid,runs,steps,taus)
