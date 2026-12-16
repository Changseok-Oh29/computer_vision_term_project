"""E3. Report table, paired check-point errors and destination-frame details."""
from matplotlib.figure import Figure
import numpy as np

from src.homography import project_points

INK = "#122d42"
TEAL = "#007266"
RUST = "#a64820"


def table_figure(path, scores, means):
    fig = Figure(figsize=(10.7, 2.24))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.axhspan(4, 5, color=INK)
    columns = [.06, .204, .357, .498, .64, .78, .924]
    rows = [["Model", "Normalization", "Re-fit", *[k.replace("-", " → ") for k in scores], "Mean (px)"]]
    for name in means:
        rows.append([name, "Yes" if name in "BD" else "No", "Yes" if name in "CD" else "No",
                     *(f"{r[name]:.3f}" for r in scores.values()), f"{means[name]:.3f}"])
    for i, row in enumerate(rows):
        if i and i % 2 == 0:
            ax.axhspan(4-i, 5-i, color="#eef4f7")
        for j, value in enumerate(row):
            ax.text(columns[j], 4.5-i, value, ha="center", va="center",
                    fontsize=12, color=INK if i else "white",
                    weight="bold" if not i or j in (0,6) else "normal")
    ax.axhline(0, color=INK, lw=2)
    fig.savefig(path, dpi=320)


def compare_points(path, points, models):
    fig = Figure(figsize=(10, 3.28))
    for i, (key, checks) in enumerate(points.items()):
        ax = fig.add_axes([.062+.318*i, .14, .282, .63])
        x = np.arange(5)
        for name, color, marker, dx in [("B", RUST, "s", -.075), ("D", TEAL, "o", .075)]:
            uv = project_points(checks[:, :2], models[key][name]["H"])
            err = np.linalg.norm(uv-checks[:, 2:], axis=1)
            ax.vlines(x+dx, 0, err, color=color, alpha=.72, lw=2)
            ax.scatter(x+dx, err, s=39, color=color, marker=marker, zorder=4,
                       label="B   Four points" if name=="B" else "D   All inliers")
        ax.set_title(key.replace("-", " → "), fontsize=12, weight="bold", color=INK)
        ax.set_xticks(x, [f"P{j+1}" for j in x])
        if not i:
            ax.set_ylabel("Error (px)", color=INK, fontsize=11)
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=2,
                       frameon=False, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d8e1e7")
        ax.tick_params(length=0, pad=6, labelcolor=INK)
        ax.spines[:].set_visible(False)
        ax.set_xlim(-.45,4.45)
        ax.set_ylim(0, max(8.5, ax.get_ylim()[1]))
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.08)


def closeups(path, images, points, models):
    # Same manual point and identical crop for both models. No check points enter the fit.
    fig = Figure(figsize=(10, 4.55))
    for x, sym, color, label in [(.285, "o", "#4dffd2", "Manual point"),
                                 (.54, "+", "#ff7346", "Projected point")]:
        keyax = fig.add_axes([x, .923, .04, .063])
        keyax.set_axis_off()
        for c, lw in [(INK, 4.4), (color, 2.1)]:
            keyax.plot(0, 0, marker=sym, ms=11, mfc="none", mec=c, mew=lw)
        fig.text(x+.04, .943, label, color=INK, fontsize=11)
    for i, (key, checks) in enumerate(points.items()):
        im = images[i+1][:,:,::-1]
        uv = np.array([project_points(checks[:,:2], models[key][n]["H"]) for n in ("B","D")])
        err = np.linalg.norm(uv-checks[:,2:], axis=2)
        j = int(np.argmax(abs(err[0]-err[1])))
        u,v = checks[j,2:]
        x = .146 + i*.286
        fig.text(x+.135,.855, f"{key.replace('-', ' → ')}    /    P{j+1}",
                 ha="center", fontsize=12, color=INK, weight="bold")
        for r, name in enumerate(["B","D"]):
            y = .456-r*.393
            if not i:
                fig.text(.126,y+.17,name, fontsize=16, ha="right", weight="bold", color=INK)
                fig.text(.126,y+.108,"Four points" if r==0 else "All inliers",
                         fontsize=11, ha="right", color=INK)
            ax = fig.add_axes([x,y,.27,.326])
            a,b = uv[r,j]
            ax.imshow(im, interpolation="nearest")
            ax.set_xlim(u-11.5,u+11.5)
            ax.set_ylim(v+6.5,v-6.5)
            ax.set_axis_off()
            for px, py, marker, color in [(u,v,"o","#4dffd2"),(a,b,"+","#ff7346")]:
                for c,lw in [(INK,4.3),(color,2.1)]:
                    ax.plot(px,py,marker=marker,ms=11,mfc="none",mec=c,mew=lw)
            ax.text(.97,.055,f"{err[r,j]:.2f} px",color="white",fontsize=10,
                    ha="right",va="bottom",transform=ax.transAxes,
                    bbox=dict(facecolor=INK,edgecolor="none",pad=2))
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=.08)


def draw_results(out, images, points, scores, means, models):
    table_figure(out/"tables/report.png", scores, means)
    compare_points(out/"figures/errors.png", points, models)
    closeups(out/"figures/reprojection.png", images, points, models)
