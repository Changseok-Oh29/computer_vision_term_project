"""E1b descriptor comparisons. The markers are original keypoints, graded in copy pixels."""
import csv
import json

import numpy as np
from matplotlib.figure import Figure

INK = "#142c40"
MUTED = "#476077"


def plot_baseline(gray, rows, panels, folder):
    fig = Figure(figsize=(10, 5.36), facecolor="white")
    fig.text(.012, .944, "SIFT baseline", fontsize=15, color=INK, weight="bold")
    fig.text(.224, .947, "Set 1   /   Frame 000   /   Rotation", fontsize=10, color=MUTED)
    for x, symbol, color, label in [(.645, "o", "#52fabc", "Correct (< 2 px)"),
                                     (.81, "x", "#ff694b", "Incorrect (≥ 2 px)")]:
        key = fig.add_axes([x, .931, .024, .051])
        key.set_axis_off()
        for edge, lw in [(INK, 3), (color, 1.8)]:
            key.plot(.5, .5, marker=symbol, ms=8, mec=edge, mew=lw, mfc="none")
        fig.text(x + .028, .947, label, fontsize=10, color=INK)
    for i, (row, (copy, xy, ok)) in enumerate(zip(rows[3:], panels[3:], strict=True)):
        x = .012 + i * .328
        mid = x + .16
        angle = row["condition"].split("_")[1]
        fig.text(mid, .854, f"{angle}° rotation", ha="center", color=INK,
                 fontsize=12, weight="bold")
        for y, image, vmax in [(.502, copy, 255), (.125, gray, 290)]:
            ax = fig.add_axes([x, y, .32, .336])
            ax.set_axis_off()
            ax.imshow(image, cmap="gray", vmin=0, vmax=vmax,
                      interpolation="nearest")
            ax.set_autoscale_on(False)
        for correct, marker, color, size in [(True, "o", "#52fabc", 2.75),
                                              (False, "x", "#ff694b", 3.65)]:
            for edge, lw in [(INK, 1.5), (color, .86)]:
                ax.plot(*xy[ok == correct].T, ls="none", marker=marker, ms=size,
                        mec=edge, mew=lw, mfc="none")
        precision = "—" if row["precision"] is None else f"{row['precision']:.1%}"
        fig.text(mid, .072, f"{row['correct']} / {row['matches']} correct    ·    {precision}",
                 ha="center", fontsize=11, weight="bold", color=INK)
    fig.text(.5, .477, "Accepted matches on the original frame", ha="center",
             fontsize=9, color=MUTED)
    fig.text(.5, .017, "Precision = correct / accepted matches     •     Location error measured in the rotated copy",
             color=MUTED, ha="center", fontsize=9)
    fig.savefig(folder / "rotation.png", dpi=400)


def plot_comparison(rows, folder, labels):
    """Paired values and signed differences, shown on separate scales."""
    from matplotlib.patches import Rectangle

    weighted = labels == ("baseline", "gaussian")
    title, legend = {
        "gaussian": ("Gaussian weighting", "Baseline → Gaussian weighted     ·     Δ = weighted − baseline"),
        "trilinear": ("Trilinear interpolation", "V1 Gaussian → V2 Gaussian + trilinear     ·     Δ = V2 − V1"),
        "clipping": ("Descriptor clipping", "V2 → V3 with clipping at 0.2     ·     Δ = V3 − V2"),
    }[labels[1]]
    fig = Figure(figsize=(10, 4.2), facecolor="white")
    fig.text(.018, .899, f"SIFT  /  {title}", color=INK, weight="bold", fontsize=16)
    fig.text(.98, .906, "Set 1    ·    Frame 000    ·    σ = 8 samples",
             color=MUTED, fontsize=11, ha="right")
    fig.text(.018, .779, "Transform", weight="bold", color=INK, fontsize=11)
    for x, heading, unit in [(.303, "Correct matches", "Δ count"), (.715, "Precision", "Δ pp")]:
        fig.text(x, .779, heading, weight="bold", fontsize=11, color=INK, ha="center")
        fig.text(x + .195, .779, unit, weight="bold", fontsize=11, color=INK, ha="center")
    for i, row in enumerate(rows):
        y = .686 - i * .102
        if not i % 2:
            fig.add_artist(Rectangle((.01, y - .049), .98, .098,
                                     facecolor="#f0f5f8", edgecolor="none", zorder=0))
        kind, level = row["condition"].split("_")
        name = "Downscale " + level.replace("x", "×") if kind == "downscale" else f"Rotation {level}°"
        fig.text(.018, y, name, fontsize=11.5, va="center", color=INK)
        for x, field, delta in [(.303, "correct", "delta_correct"), (.715, "precision", "delta_pp")]:
            for dx, key in zip((-.052, .052), labels, strict=True):
                value = row[key + "_" + field]
                label = "—" if value is None else (f"{value:.2%}" if field == "precision" else str(value))
                fig.text(x + dx, y, label, fontsize=11, va="center", ha="center",
                         weight="bold" if dx > 0 else "normal", color=INK if dx > 0 else MUTED)
            fig.text(x, y, "→", ha="center", va="center", color=MUTED, fontsize=11)
            change = row[delta]
            if change is None:
                continue
            limit = max(1, max(abs(r[delta] or 0) for r in rows))
            center = x + (.209 if weighted else .166)
            length = (.091 if weighted else .044) * change / limit
            color = "#00796a" if change > 0 else "#bd4c28" if change < 0 else MUTED
            fig.add_artist(Rectangle((center, y - .015), length, .03, color=color, lw=0))
            fig.add_artist(Rectangle((center - .00065, y - .033), .0013, .066, color=MUTED, lw=0))
            label = f"{change:+.2f}" if delta == "delta_pp" else f"{change:+d}"
            fig.text(x + .274, y, "0" if change == 0 else label, va="center", ha="right", fontsize=10.5,
                     color=color, weight="bold")
    fig.text(.018, .044, legend + "     ·     pp = percentage points",
             fontsize=10, color=MUTED)
    fig.savefig(folder / "comparison.png", dpi=400)


def plot_changes(gray, xy, rows, old, new, folder):
    """Mark original points whose correct-match status changed after interpolation."""
    fig = Figure(figsize=(10, 3.98), facecolor="white")
    fig.text(.015, .897, "Which matches changed?", color=INK, fontsize=15, weight="bold")
    fig.text(.985, .903, "Frame 000    /    V1 Gaussian → V2 Gaussian + trilinear",
             color=MUTED, fontsize=10.5, ha="right")
    angles = {row["condition"]: (a, b) for row, a, b in zip(rows, old, new, strict=True)}
    for x, angle in [(.015, 15), (.51, 30)]:
        a, b = angles[f"rotation_{angle}"]
        gained = (a != 1) & (b == 1)
        lost = (a == 1) & (b != 1)
        fig.text(x, .795, f"{angle}° rotation", color=INK, weight="bold", fontsize=12)
        fig.text(x + .475, .795, f"{gained.sum()} gained    /    {lost.sum()} lost",
                 fontsize=11, color=MUTED, ha="right")
        ax = fig.add_axes([x, .094, .475, .672])
        ax.set_axis_off()
        ax.imshow(gray, cmap="gray", vmin=0, vmax=300, interpolation="nearest")
        ax.set_autoscale_on(False)
        for mask, marker, color in [(gained, "o", "#58ffd0"), (lost, "x", "#ff7043")]:
            for edge, lw in [(INK, 2.6), (color, 1.45)]:
                ax.plot(*xy[mask].T, ls="none", marker=marker, mfc="none", mec=edge, ms=6, mew=lw)
    fig.text(.5, .028, "Green circles = correct only in V2     •     Orange crosses = correct only in V1     •     Unchanged points omitted",
             ha="center", color=MUTED, fontsize=10)
    fig.savefig(folder / "rotation_changes.png", dpi=400)


def plot_clipping(folder, index, before, capped, after, limit):
    """Same 128 histogram entries before capping, after capping, and after L2."""
    fig = Figure(figsize=(10, 4.2), facecolor="white")
    fig.text(.047, .902, "How clipping changes a descriptor", color=INK, weight="bold", fontsize=16)
    fig.text(.98, .91, f"Frame 000   /   Descriptor {index}   /   Largest V2 peak",
             color=MUTED, fontsize=10, ha="right")
    top = max(before.max(), after.max(), limit) * 1.15
    for k, (title, vector, color) in enumerate([
            ("1   V2  ·  L2 normalized", before, "#45647e"),
            ("2   Capped at 0.2", capped, "#b74c22"),
            ("3   V3  ·  L2 normalized again", after, "#00796a")]):
        ax = fig.add_axes([.05 + k * .32, .175, .28, .55])
        ax.bar(range(128), vector, width=.92, color=color)
        ax.set(xlim=(-1, 128), ylim=(0, top), xticks=[0, 32, 64, 96, 127], yticks=[0, limit])
        ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=9)
        ax.axhline(limit, color=INK, lw=.9, linestyle="--")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, fontsize=11, color=INK, weight="bold", loc="left", pad=12)
        ax.text(.98, .96, f"Peak {vector.max():.3f}", ha="right", va="top",
                transform=ax.transAxes, color=color, fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.86))
    fig.text(.5, .045, "Descriptor component index     ·     The dashed line marks the intermediate cap.",
             ha="center", fontsize=10, color=MUTED)
    fig.savefig(folder / "descriptor.png", dpi=350)


def plot_ablation(comparisons, folder):
    """Show the signed changes after removing one component, always relative to V3."""
    from matplotlib.patches import Rectangle

    methods = [("gaussian_weighting", "Gaussian"), ("trilinear", "Trilinear"),
               ("clipping", "Clipping")]
    grid = {(r["condition"], r["removed"]): r for r in comparisons}
    conditions = list(dict.fromkeys(r["condition"] for r in comparisons))
    fig = Figure(figsize=(10, 4.75), facecolor="white")
    fig.text(.018, .91, "SIFT  /  Leave-one-out comparison", color=INK, weight="bold", fontsize=16)
    fig.text(.982, .92, "Set 1   ·   Frame 000   ·   Change = after removal − V3",
             color=MUTED, ha="right", fontsize=10)
    fig.text(.018, .748, "Transform", color=INK, weight="bold", fontsize=11)
    for x, field, base, title in [(.174, "delta_correct", "final_correct", "Correct matches"),
                                  (.591, "delta_pp", "final_precision", "Precision  ·  change in pp")]:
        fig.text(x + .194, .816, title, color=INK, weight="bold", ha="center", fontsize=12)
        for j, label in enumerate(["V3"] + [m[1] for m in methods]):
            fig.text(x + .047 + .098*j, .748, label, color=MUTED, ha="center", fontsize=10.3)
        for i, cond in enumerate(conditions):
            y = .681 - i*.101 - (.014 if i >= 3 else 0)
            if field == "delta_correct":
                kind, val = cond.split("_")
                label = "Downscale " + val.replace("x", "×") if kind == "downscale" else f"Rotation {val}°"
                fig.text(.018, y, label, color=INK, va="center", fontsize=11)
            v = grid[cond, methods[0][0]][base]
            value = "—" if v is None else (str(v) if base == "final_correct" else f"{v:.2%}")
            fig.text(x + .047, y, value, va="center", ha="center", fontsize=10.8, color=MUTED)
            for j, (key, _) in enumerate(methods, 1):
                d = grid[cond, key][field]
                bg, fg = "#eef2f5", MUTED
                if d is not None and d != 0:
                    bg, fg = ("#d8efe9", "#006c58") if d > 0 else ("#fce4d9", "#a13f23")
                cx = x + .047 + .098*j
                fig.add_artist(Rectangle((cx-.047, y-.047), .094, .094, facecolor=bg, lw=0))
                label = "—" if d is None else ("0" if d == 0 else
                        (f"{d:+d}" if field == "delta_correct" else f"{d:+.2f}"))
                fig.text(cx, y, label, color=fg, va="center", ha="center", fontsize=11, weight="bold")
    fig.text(.018, .047, "Each named column removes only that component. Negative values indicate a loss after removal.",
             color=MUTED, fontsize=10)
    fig.savefig(folder / "comparison.png", dpi=400)


PANELS = [
    ("baseline", "V0   Baseline"),
    ("gaussian", "V1   + Gaussian"),
    ("trilinear", "V2   + Trilinear"),
    ("clipping", "V3   + Clipping"),
    ("ablation/without_gaussian_weighting", "V3 − Gaussian"),
    ("ablation/without_trilinear", "V3 − Trilinear"),
]


def plot_errors(base, frame):
    """Figure 2. Inspect a fixed target in the 3x copy after the six runs."""
    rgb = frame[..., ::-1]
    target = (317, 196)
    w, h = 178, 84.5
    fig = Figure(figsize=(w/25.4, h/25.4), facecolor="white")
    ink, warm, cool = "#132b40", "#ff4c26", "#13ebff"
    def label(x, y, s, size=8.5, bold=False, align="left", color=ink):
        fig.text(x/w, y/h, s, color=color, fontsize=size, weight="bold" if bold else "normal",
                 ha=align, va="center")
    def mark(ax, x, y, cross):
        if cross:
            for c, width in [(ink, 1.85), (warm, .96)]:
                ax.plot(x, y, ls="none", marker="x", ms=3.45, mew=width, mec=c, mfc="none")
        else:
            ax.annotate("", xy=(x,y), xytext=(-13, -6), textcoords="offset points",
                        arrowprops=dict(arrowstyle="simple,head_length=6,head_width=7,tail_width=2.8",
                                        mutation_scale=1,fc=cool,ec=ink,linewidth=.85,shrinkA=0,shrinkB=0))
    label(.5, 80.8, "3× downscale", 9.2, True)
    for x, text, cross in [(33, "False match to (317, 196)", True),
                            (108, "Expected source location", False)]:
        ax = fig.add_axes([(x-2)/w, 78.8/h, 4/w, 4/h])
        ax.set_axis_off()
        if cross:
            mark(ax, .5, .5, True)
        else:
            mark(ax, .92, .8, False)
        label(x+3, 80.8, text, 8.45)
    for n, (folder, title) in enumerate(PANELS):
        path = base/folder
        cfg = json.loads((path / "config.json").read_text(encoding="utf8"))
        transform = np.asarray(next(v["T"] for v in cfg["copies"] if v["name"] == "downscale_3x"))
        center = np.linalg.solve(transform, [*target, 1])
        with (path / "downscale_3x.csv").open(encoding="utf8") as f:
            pairs = list(csv.DictReader(f))
        mistakes = [r for r in pairs if not int(r["correct"])]
        selected = [r for r in mistakes if (float(r["x_copy"]),float(r["y_copy"])) == target]
        points = np.array([(float(r["x_original"]), float(r["y_original"])) for r in selected]).reshape(-1, 2)
        pos = points @ transform[:2,:2].T + transform[:2,2]
        if np.any(np.linalg.norm(pos - target, axis=1) < cfg["tolerance_copy_px"]):
            raise ValueError("Selected a correct match for the error panel")
        x = .5 + 59.5 * (n%3)
        y = 39.5 if n < 3 else .65
        pw = 58
        ph = pw * frame.shape[0] / frame.shape[1]
        label(x, y+ph+2.85, title, 8.35, True)
        label(x+pw-.35, y+ph+2.85, f"{len(points)} errors", 8.55, True, "right", "#9d361b")
        ax = fig.add_axes([x/w, y/h, pw/w, ph/h])
        ax.set_axis_off()
        ax.imshow(rgb, interpolation="nearest")
        ax.set_autoscale_on(False)
        mark(ax,*points.T,True)
        mark(ax,*center[:2],False)
    fig.savefig(base / "ablation/frame_comparison.png", dpi=600)
