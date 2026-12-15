import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects


NAVY, TEAL, RUST = "#102d44", "#00766a", "#bf4d1d"


def plot_candidates(a, b, xa, xb, st, target, set_id, ratio):
    """직전 기술자 예시 좌표와 그 근처의 통과 사례를 나란히 표시한다."""
    order = np.argsort(np.sum((xa - [1085, 367])**2, axis=1))
    samples = [order[0]]
    opposite = order[st["keep"][order] != st["keep"][order[0]]]
    if len(opposite):
        samples.append(opposite[0])
    fig = Figure(figsize=(11.8, 7.1), facecolor="#f4f7f9")
    fig.text(.04, .926, "Why the second neighbor matters", size=21, color=NAVY, weight="bold")
    fig.text(.04, .877, f"Set {set_id}    /    000 to 001    /    128-D Euclidean distance    /    81 × 81 pixel crops",
             size=12, color=NAVY)
    for k, title in enumerate(["Query in 000", "Nearest in 001", "Second in 001", "Lowe’s ratio test"]):
        fig.text(.04 + k*.236, .794, title, weight="bold", color=NAVY, size=13)
    for row, i in enumerate(samples):
        bottom = .49 - row*.407
        color = TEAL if st["keep"][i] else RUST
        j, k = st["neighbors"][i]
        for col, (img, (x, y)) in enumerate([(a, xa[i]), (b, xb[j]), (b, xb[k])]):
            left = .04 + col*.236
            ax = fig.add_axes([left, bottom, .17, .282])
            ax.imshow(img, interpolation="nearest")
            ax.plot(x, y, "o", ms=14, mfc="none", mec="#ffdf49", mew=2,
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="#142a39")])
            ax.set(xlim=(x-40.5, x+40.5), ylim=(y+40.5, y-40.5))
            ax.set_axis_off()
            fig.text(left, bottom-.038, f"({x:g}, {y:g})", size=11, color=NAVY)
        first, second = st["distances"][i]
        r = st["ratios"][i]
        decision = "KEEP" if st["keep"][i] else "REJECT"
        fig.text(.748, bottom+.194, f"{first:.4f} / {second:.4f}", color=NAVY, size=14)
        fig.text(.748, bottom+.113, f"{r:.4f}", color=color, size=24, weight="bold")
        fig.text(.748, bottom+.043, f"{decision}   /   cutoff {ratio}", color=color, size=12, weight="bold")
    fig.savefig(target, dpi=140)


def plot_pairs(pairs, target, set_id, name, ratio, start):
    """각 쌍에서 고정 난수로 최대 30개를 뽑는다. 기하 검증 전의 결과다."""
    rng = np.random.default_rng(42)
    fig = Figure(figsize=(13, 13), facecolor="#f4f7f9")
    fig.text(.04, .955, f"{name} + SIFT    /    Set {set_id}", color=NAVY, size=21, weight="bold")
    fig.text(.04, .927, f"L2 distance   ·   ratio < {ratio}   ·   random sample per pair   ·   before RANSAC",
             color=TEAL, size=13)
    for k, (a, b, p, q) in enumerate(pairs):
        bottom = .626 - k*.296
        ax = fig.add_axes([.04, bottom, .92, .254])
        ax.imshow(np.concatenate((a, b), axis=1))
        shown = rng.choice(len(p), size=min(30, len(p)), replace=False)
        for i in shown:
            (x, y), (u, v) = p[i], q[i]
            ax.plot([x, u+a.shape[1]], [y, v], color="#62fff2", lw=.85, marker="o",
                    ms=3.6, mfc="#ffde51", mec=NAVY, mew=.48,
                    path_effects=[patheffects.withStroke(linewidth=1.75, foreground="#092339a0")])
        ax.set_axis_off()
        ax.set_title(f"Frame {start+k:03}   →   {start+k+1:03}      /      {len(shown)} of {len(p)} matches shown",
                     loc="left", weight="bold", color=NAVY, pad=7, size=12)
    fig.savefig(target, dpi=145, bbox_inches="tight", pad_inches=.35)
