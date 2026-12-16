"""E1a A. Draw a reproducible blind sample before RANSAC, then score human labels."""
import base64
from collections import Counter
from dataclasses import asdict
import hashlib
import json

import cv2
import numpy as np

from src.harris import detect_harris, non_maximum_suppression
from src.sift_detector import detect_sift

from src.outputs import save_json, table
from src.pipeline import DETECTORS, Settings, run_pipeline

SEED = 42
PER_GROUP = 50
LABELS = ("correct", "incorrect", "unsure")


def draw_samples(groups, seed=SEED, count=PER_GROUP):
    """Simple random sampling without replacement within each detector/frame pair."""
    rng = np.random.default_rng(seed)
    rows = []
    for detector, k, pair in groups:
        size = len(pair.matches)
        for index in rng.choice(size, min(size, count), replace=False):
            i, j = pair.matches[index]
            rows.append(dict(detector=detector, pair=k, match_index=int(index),
                             i=int(i), j=int(j), a=pair.src[index].tolist(),
                             b=pair.dst[index].tolist()))
    rng.shuffle(rows)
    return rows


def check_labels(payload, fingerprint, n):
    if not isinstance(payload, dict) or payload.get("sample_id") != fingerprint:
        raise ValueError("Labels belong to a different sample. Check labels.json.")
    labels = payload.get("labels")
    if not isinstance(labels, list) or len(labels) != n or any(x not in LABELS for x in labels):
        raise ValueError("Use a complete review for labels.json. Resume partial work in the viewer.")
    return labels


def summarize(groups, rows, labels):
    """Report confirmed counts and the two extreme treatments of uncertain labels."""
    counts = {}
    for row, label in zip(rows, labels, strict=True):
        key = row["detector"], row["pair"]
        counts.setdefault(key, Counter())[label] += 1
    for detector, k, pair in groups:
        total = len(pair.matches)
        c = counts.get((detector, k), Counter())
        n, yes, unsure = sum(c.values()), c["correct"], c["unsure"]
        row = [detector, f"{k:03}_{k+1:03}", total, n]
        if not n or c[None]:
            yield row + [None]*8
            continue
        low, high = yes / n, (yes + unsure) / n
        yield row + [yes, c["incorrect"], unsure, yes/(n-unsure) if n > unsure else None,
                     low, high, total*low, total*high]


def write_viewer(root, path, blobs, rows, fingerprint, labels):
    # Omit detector, distances, RANSAC and population counts from the viewer.
    payload = dict(sample_id=fingerprint, labels=labels,
                   pictures=[base64.b64encode(b).decode("ascii") for b in blobs],
                   items=[[r["pair"], r["a"], r["b"]] for r in rows])
    template = (root / "visualization/e1a_review.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__DATA__", json.dumps(payload, allow_nan=False)),
                    encoding="utf-8")


def plot_counts(summary, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    y = np.arange(len(summary))
    left = np.zeros(len(summary))
    for i, (name, color) in enumerate(zip(LABELS, ["#047568", "#b94532", "#d5a439"])):
        values = np.array([row[4+i] or 0 for row in summary])
        bars = ax.barh(y, values, left=left, label=name.title(), color=color)
        ax.bar_label(bars, labels=[str(x) if x else "" for x in values],
                     label_type="center", color="white", weight="bold")
        left += values
    ax.set_yticks(y, [f"{r[0].upper()}   {r[1].replace('_', ' → ')}" for r in summary])
    ax.invert_yaxis()
    ax.set_xlabel("Manually reviewed matches")
    ax.set_title("Set 1  /  E1a   •   Adjacent frames", loc="left", pad=15, weight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False)
    fig.savefig(path, dpi=160)


def sample_settings(settings):
    """Preserve the original sample ID when later E1b options are disabled."""
    cfg = asdict(settings)
    for option in ("gaussian_weighting", "trilinear", "clipping"):
        if cfg[option] is False:
            del cfg[option]
    return cfg


def run_adjacent(root, frames, images):
    if len(images) < 2:
        raise ValueError("Need at least two frames")
    folder = root / "results/experiments/E1a/adjacent"
    source = root / "data/frames/set1"
    blobs = [(source / f["file"]).read_bytes() for f in frames]
    settings = Settings()
    groups = []
    for detector in DETECTORS:
        print(f"E1a / {detector} / matching before RANSAC", flush=True)
        result = run_pipeline(images, detector, settings=settings, until="matching")
        groups.extend((detector, k, p) for k, p in enumerate(result.pairs))
    rows = draw_samples(groups)
    if not rows:
        raise ValueError("No candidate matches")
    config = dict(seed=SEED, per_group=PER_GROUP, before_ransac=True,
                  settings=sample_settings(settings), input_files=[f["file"] for f in frames],
                  input_sha256=[hashlib.sha256(b).hexdigest() for b in blobs])
    encoded = json.dumps([config, rows], sort_keys=True, allow_nan=False).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    config.update(sample_id=fingerprint, sampled=len(rows))
    label_path = root / "data/annotations/e1a/labels.json"
    config_path = folder / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("sample_id") != fingerprint:
            raise ValueError("Sample changed. Preserve the previous adjacent directory before re-running.")
    labels = [None] * len(rows)
    if label_path.exists():
        labels = check_labels(json.loads(label_path.read_text(encoding="utf-8-sig")),
                              fingerprint, len(rows))
    elif (folder / "review_counts.png").exists():
        raise ValueError("Restore labels.json before rebuilding a completed review.")
    folder.mkdir(exist_ok=True, parents=True)
    save_json(config_path, config)
    table(folder / "sample.csv", "review_id detector pair match_index i j x_a y_a x_b y_b",
          ([idx, r["detector"], "{:03}_{:03}".format(r["pair"], r["pair"]+1),
            r["match_index"], r["i"], r["j"], *r["a"], *r["b"]]
           for idx, r in enumerate(rows, 1)))
    summary = list(summarize(groups, rows, labels))
    table(folder / "summary.csv", "detector pair matches sampled correct incorrect unsure "
          "precision_decided precision_low precision_high estimated_correct_low estimated_correct_high",
          summary)
    write_viewer(root, folder / "review.html", blobs, rows, fingerprint, labels)
    print(f"Review {len(rows)} matches: {folder / 'review.html'}")
    if label_path.exists():
        plot_counts(summary, folder / "review_counts.png")
        print("Scored data/annotations/e1a/labels.json. See summary.csv and review_counts.png.")
    else:
        raise ValueError("Unscored. Save the completed labels.json under data/annotations/e1a/ and repeat.")
    return summary


def detector_checks(folder, frames, images):
    """Reproduce the development log. These counts never change the matching settings."""
    gray = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    stages = {}
    detect_harris(gray, stages=stages)
    response = stages["response"]
    peak = max(0.0, response.max())
    rows = []
    for size in (5, 7, 9, 11, 15):
        # An above-threshold maximum cannot be suppressed by a weaker neighbor.
        maxima = non_maximum_suppression(response, size)
        for ratio in (0.01, 0.02, 0.03, 0.05, 0.10):
            keep = maxima & (response > ratio * peak)
            rows.append([ratio, size, keep.sum(), keep[390:454, 862:1006].sum(),
                         keep[350:414, 452:596].sum()])
    table(folder / "harris_grid.csv", "ratio nms_size corners stone joint", sorted(rows))
    counts = []
    for frame, image in zip(frames, images, strict=True):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for threshold in (0.015, 0.025):
            xy, _ = detect_sift(gray, contrast_threshold=threshold)
            counts.append([frame["file"], threshold, len(xy)])
    table(folder / "sift_contrast.csv", "frame contrast_threshold detections", counts)


def run_e1a(root, frames, images):
    """Table 1: manual samples and exhaustive synthetic scores have different denominators."""
    from experiments.e1a_downscale import run_downscaled

    adjacent = run_adjacent(root, frames, images)
    scaled = run_downscaled(root, frames[0], images[0])
    report = []
    for detector in DETECTORS:
        pairs = [row for row in adjacent if row[0] == detector]
        matches, sampled, correct = (sum(r[k] for r in pairs) for k in (2, 3, 4))
        estimate = sum(r[10] for r in pairs)
        report.append(["adjacent", detector, correct, sampled, correct / sampled,
                       matches, estimate])
    for r in scaled:
        report.append([f"downscale_{r['factor']:g}x", r["detector"], r["correct"],
                       r["matches"], r["precision"], r["matches"], None])
    table(root / "results/experiments/E1a/summary.csv",
          "condition detector correct evaluated precision total_matches estimated_correct",
          report)
    detector_checks(root / "results/experiments/E1a", frames, images)
