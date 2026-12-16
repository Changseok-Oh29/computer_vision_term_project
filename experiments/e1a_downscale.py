"""E1a B. Match a single original frame independently to each downscaled copy."""
import hashlib

import cv2
import numpy as np

from provided.test_pairs import FACTORS, correct_matches, downscaled_copy
from src.outputs import save_json, table
from src.pipeline import DETECTORS, Settings, extract_features, match_pair

TOLERANCE = 2.0


def score_copy(a, b, transform, ratio):
    """Index the retained descriptors, not the unfiltered detector coordinates."""
    pair = match_pair(a, b, ratio)
    ok = correct_matches(a.xy, b.xy, pair.matches, transform, tol=TOLERANCE)
    # Keep the expected position and measured error for auditing each decision.
    expected = pair.src @ transform[:2, :2].T + transform[:2, 2]
    errors = np.linalg.norm(expected - pair.dst, axis=1)
    return pair, ok, expected, errors


def save_matches(path, pair, ok, expected, errors):
    query, train = pair.matches.T
    st = pair.neighbors
    table(path, "i j x_original y_original x_copy y_copy expected_x expected_y error_px "
          "d1 d2 ratio correct",
          zip(query, train, *pair.src.T, *pair.dst.T, *expected.T, errors,
              *st["distances"][query].T, st["ratios"][query], ok.astype(int), strict=True))


def run_downscaled(root, frame, image):
    """Use the same input, detector settings and ratio as the Set 1 adjacent comparison."""
    folder = root / "results/experiments/E1a/downscaled"
    folder.mkdir(parents=True, exist_ok=True)
    source = root / "data/frames/set1" / frame["file"]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cfg = Settings()
    originals = {d: extract_features(gray, d, cfg) for d in DETECTORS}
    config = dict(source=source.relative_to(root).as_posix(),
                  input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  width=gray.shape[1], height=gray.shape[0], ratio=cfg.ratio,
                  threshold_ratio=cfg.threshold_ratio, nms_size=cfg.nms_size,
                  contrast_threshold=cfg.contrast_threshold, octaves=cfg.octaves,
                  scales=cfg.scales, sigma0=cfg.sigma0, tolerance_copy_px=TOLERANCE,
                  score="provided.test_pairs.correct_matches", before_ransac=True, copies=[])
    rows, panels = [], []
    for factor in FACTORS:
        small, transform = downscaled_copy(gray, factor)
        h, w = small.shape
        config["copies"].append(dict(factor=factor, width=w, height=h, T=transform.tolist()))
        for detector in DETECTORS:
            a = originals[detector]
            b = extract_features(small, detector, cfg)
            pair, ok, expected, errors = score_copy(a, b, transform, cfg.ratio)
            total, correct = len(ok), int(ok.sum())
            row = dict(detector=detector, factor=factor, width=w, height=h,
                       detected_original=len(a.raw), detected_copy=len(b.raw),
                       valid_original=len(a.xy), valid_copy=len(b.xy),
                       matches=total, correct=correct, incorrect=total-correct,
                       precision=correct/total if total else None)
            # Diagnostic only. Keep every many-to-one match in the official score.
            repeated = np.zeros(total, dtype=bool)
            if total:
                target = int(np.bincount(pair.matches[:, 1]).argmax())
                repeated = pair.matches[:, 1] == target
            row.update(distinct_targets=len(np.unique(pair.matches[:, 1])),
                       most_selected_j=target if total else None,
                       selections=int(repeated.sum()), wrong_at_target=int((repeated & ~ok).sum()))
            rows.append(row)
            panels.append((pair.src, ok, small, pair.dst, repeated))
            save_matches(folder / f"{detector}_{factor:g}x.csv", pair, ok, expected, errors)
            print(f"E1a / {detector} / {factor:g}x: {correct}/{total} correct", flush=True)

    save_json(folder / "config.json", config)
    table(folder / "summary.csv", " ".join(rows[0]), [r.values() for r in rows])
    from visualization.e1a_downscale import plot_downscaled
    plot_downscaled(rows, panels, gray, folder)
    print(f"Downscaled results: {folder}")
    return rows
