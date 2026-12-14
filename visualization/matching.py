"""Set 1 인접 프레임 매칭. python -m visualization.matching"""

import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.harris import detect_harris
from src.sift_descriptor import describe_sift
from src.matching import match_descriptors

RATIO = 0.75
NAVY, TEAL, RUST = "#102d44", "#00766a", "#bf4d1d"


def features(path):
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    corners, _ = detect_harris(gray)
    xy, desc = describe_sift(gray, corners)
    return bgr[:, :, ::-1], xy, desc


def set1_frames():
    source = ROOT / "data/frames/set1"
    saved = json.loads((source / "summary.json").read_text(encoding="utf-8"))["saved"]
    return [source / item["file"] for item in saved]


def plot_candidates(a, b, xa, xb, st, target):
    """직전 기술자 예시 좌표와 그 근처의 통과 사례를 나란히 표시한다."""
    order = np.argsort(np.sum((xa - [1085, 367])**2, axis=1))
    samples = [order[0]]
    opposite = order[st["keep"][order] != st["keep"][order[0]]]
    if len(opposite):
        samples.append(opposite[0])
    fig = Figure(figsize=(11.8, 7.1), facecolor="#f4f7f9")
    fig.text(.04, .926, "Why the second neighbor matters", size=21, color=NAVY, weight="bold")
    fig.text(.04, .877, "Set 1    /    000 to 001    /    128-D Euclidean distance    /    81 × 81 pixel crops",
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
        fig.text(.748, bottom+.043, f"{decision}   /   cutoff {RATIO}", color=color, size=12, weight="bold")
    fig.savefig(target, dpi=140)


def plot_pairs(pairs, target):
    """각 쌍에서 고정 난수로 최대 30개를 뽑는다. 기하 검증 전의 결과다."""
    rng = np.random.default_rng(42)
    fig = Figure(figsize=(13, 13), facecolor="#f4f7f9")
    fig.text(.04, .955, "Harris + SIFT    /    Set 1", color=NAVY, size=21, weight="bold")
    fig.text(.04, .927, f"L2 distance   ·   ratio < {RATIO}   ·   random sample per pair   ·   before RANSAC",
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
        ax.set_title(f"Frame {k:03}   →   {k+1:03}      /      {len(shown)} of {len(p)} matches shown",
                     loc="left", weight="bold", color=NAVY, pad=7, size=12)
    fig.savefig(target, dpi=145)


def main():
    stats = ROOT / "results/pipeline/03_matching/statistics"
    figs = ROOT / "results/pipeline/03_matching"
    for folder in (stats, figs):
        folder.mkdir(parents=True, exist_ok=True)
    paths = set1_frames()
    features_by_frame = [features(path) for path in paths]
    pairs = []
    summary = []
    for n, ((a, xa, da), (b, xb, db)) in enumerate(zip(features_by_frame, features_by_frame[1:])):
        st = {}
        matches = match_descriptors(da, db, ratio=RATIO, stages=st)
        label = f"{n:03}_{n+1:03}"
        i, j = matches.T
        pairs.append((a, b, xa[i], xb[j]))
        print(f"{label}   descriptors {len(da)} -> {len(db)}   ratio < {RATIO}   kept {len(matches)}")
        summary.append([label, len(da), len(db), RATIO, len(matches)])
        # 파일의 인덱스는 원래 Harris 번호가 아니라 유효 기술자 배열의 행 번호이다.
        with (stats / f"set1_{label}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["i", "j", "x_a", "y_a", "x_b", "y_b", "d1", "d2", "ratio"])
            for u, v in matches:
                writer.writerow([u, v, *xa[u], *xb[v], *st["distances"][u], st["ratios"][u]])
        if n == 0 and len(da) and len(db) >= 2:
            plot_candidates(a, b, xa, xb, st, figs / "set1_candidates.png")
    plot_pairs(pairs, figs / "set1_matches.png")
    with (stats / "set1_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair", "descriptors_a", "descriptors_b", "threshold", "matches"])
        writer.writerows(summary)


if __name__ == "__main__":
    main()
