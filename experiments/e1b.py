"""E1b. Compare SIFT descriptor variants on the same six known transforms."""
from dataclasses import replace
import hashlib

import cv2
import numpy as np

from experiments.e1a_downscale import TOLERANCE, save_matches, score_copy
from provided.test_pairs import ANGLES, FACTORS, downscaled_copy, rotated_copy
from src.sift_descriptor import CLIP_LIMIT, WINDOW_SIGMA
from src.outputs import save_json, table
from src.pipeline import Settings, extract_features


def copies(gray):
    for factor in FACTORS:
        yield f"downscale_{factor:g}x", *downscaled_copy(gray, factor)
    for angle in ANGLES:
        yield f"rotation_{angle}", *rotated_copy(gray, angle)


def coverage(xy, targets, transform, shape):
    """Diagnostic only. Never filter official matches by overlap or available targets."""
    h, w = shape
    expected = xy @ transform[:2, :2].T + transform[:2, 2]
    inside = np.all((expected >= 0) & (expected <= [w - 1, h - 1]), axis=1)
    possible = np.zeros(len(xy), dtype=bool)
    for start in range(0, len(xy), 128):
        offset = expected[start:start + 128, None, :] - targets[None, :, :]
        possible[start:start + 128] = np.any(np.sum(offset**2, axis=2) < TOLERANCE**2, axis=1)
    return inside, possible


def run_version(root, frame, image, version, cfg, *, parent=None):
    folder = (root / "results/experiments/E1b" if parent is None else parent) / version
    folder.mkdir(parents=True, exist_ok=True)
    source = root / "data/frames/set1" / frame["file"]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    a = extract_features(gray, "sift", cfg)
    config = dict(version=version, source=source.relative_to(root).as_posix(),
                  input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  width=gray.shape[1], height=gray.shape[0], detector="sift",
                  contrast_threshold=cfg.contrast_threshold, octaves=cfg.octaves,
                  scales=cfg.scales, sigma0=cfg.sigma0, ratio=cfg.ratio,
                  tolerance_copy_px=TOLERANCE, score="provided.test_pairs.correct_matches",
                  before_ransac=True, copies=[])
    if cfg.gaussian_weighting:
        config.update(gaussian_weighting=True, sigma_samples=WINDOW_SIGMA,
                      weighting_stage="aligned descriptor only", border_fraction=0.1)
    if cfg.trilinear:
        config.update(trilinear=True, spatial_centers_samples=[-6, -2, 2, 6],
                      outside_votes="discard", circular_orientation_bins=8)
    if cfg.clipping:
        config.update(clipping=True, clip_limit=CLIP_LIMIT,
                      normalization="L2, component cap, L2")
    if parent is not None:
        config.update({field: getattr(cfg, field) for field in COMPONENTS})
        config["reference"] = "clipping"
    rows, panels, outcomes, targets = [], [], [], []
    for name, copy, transform in copies(gray):
        h, w = copy.shape
        config["copies"].append(dict(name=name, width=w, height=h, T=transform.tolist()))
        b = extract_features(copy, "sift", cfg)
        pair, ok, expected, errors = score_copy(a, b, transform, cfg.ratio)
        save_matches(folder / f"{name}.csv", pair, ok, expected, errors)
        inside, possible = coverage(a.xy, b.xy, transform, copy.shape)
        query = pair.matches[:, 0]
        total, correct = len(ok), int(ok.sum())
        row = dict(condition=name, matches=total, correct=correct, incorrect=total-correct,
                   precision=correct/total if total else None,
                   error_below_1e_7=int((errors < 1e-7).sum()),
                   detected_original=len(a.raw), valid_original=len(a.xy),
                   detected_copy=len(b.raw), valid_copy=len(b.xy),
                   inside=int(inside.sum()), with_candidate=int(possible.sum()),
                   wrong_outside=int((~inside[query] & ~ok).sum()),
                   wrong_with_candidate=int((possible[query] & ~ok).sum()),
                   rejected_with_candidate=int((possible & ~pair.neighbors["keep"]).sum()))
        rows.append(row)
        if total:
            train = pair.matches[:, 1]
            j = int(np.bincount(train).argmax())
            selected = train == j
            x, y = b.xy[j]
            targets.append((version, name, j, x, y, int(selected.sum()),
                            int((selected & ~ok).sum())))
        status = np.full(len(a.xy), -1, dtype=np.int8)  # -1 rejected, 0 wrong, 1 correct
        status[query] = ok
        outcomes.append(status)
        if version == "baseline":
            panels.append((copy, pair.src, ok))
        value = f"{correct/total:.1%}" if total else "n/a"
        print(f"E1b / {version} / {name}: {correct}/{total} correct ({value})", flush=True)
    save_json(folder / "config.json", config)
    table(folder / "summary.csv", " ".join(rows[0]), [row.values() for row in rows])
    if version == "baseline":
        from visualization.e1b import plot_baseline
        plot_baseline(gray, rows, panels, folder)
    print(f"E1b {version}: {folder}")
    return rows, outcomes, a.xy, targets, a.descriptors


def compare_version(rows0, rows1, outcomes0, outcomes1, mask, labels=("baseline", "gaussian")):
    """Compare the same original descriptor indices, including ratio-test rejections."""
    result = []
    for before, after, old, new in zip(rows0, rows1, outcomes0, outcomes1, strict=True):
        if before["condition"] != after["condition"]:
            raise ValueError("Different transform order")
        a, b = old[mask], new[mask]
        row = dict(condition=before["condition"], valid_original=int(mask.sum()))
        for label, scores in zip(labels, (a, b), strict=True):
            total = int((scores >= 0).sum())
            good = int((scores == 1).sum())
            row[label + "_matches"] = total
            row[label + "_correct"] = good
            row[label + "_precision"] = good / total if total else None
        row["gained"] = int(((a != 1) & (b == 1)).sum())
        row["lost"] = int(((a == 1) & (b != 1)).sum())
        row["delta_correct"] = row["gained"] - row["lost"]
        pa, pb = (row[label + "_precision"] for label in labels)
        row["delta_pp"] = None if pa is None or pb is None else 100 * (pb - pa)
        result.append(row)
    return result


def border_mask(xy, shape):
    """Exploratory subset: outer 10% on each side of the ORIGINAL frame."""
    h, w = shape
    u, v = ((xy + 0.5) / [w, h]).T
    return (u < .1) | (u >= .9) | (v < .1) | (v >= .9)


def save_comparison(folder, previous, current, labels, image):
    base, old, xy, targets0, before = previous
    next_rows, new, xy_new, targets1, after = current
    if not np.array_equal(xy, xy_new):
        raise ValueError("The two versions must use identical original keypoints")
    table(folder / "most_selected.csv", "version condition j x_copy y_copy matches wrong",
          targets0 + targets1)
    for name, mask in [("comparison", np.ones(len(xy), dtype=bool)),
                       ("border", border_mask(xy, image.shape[:2]))]:
        rows = compare_version(base, next_rows, old, new, mask, labels)
        table(folder / f"{name}.csv", " ".join(rows[0]), [r.values() for r in rows])
        if name == "comparison":
            from visualization.e1b import plot_comparison
            plot_comparison(rows, folder, labels)
    if labels[1] in ("trilinear", "clipping"):
        # Count every transition, including original points rejected by both ratios.
        states = [(-1, "rejected"), (0, "wrong"), (1, "correct")]
        transitions = []
        for row, a, b in zip(base, old, new, strict=True):
            for u, left in states:
                for v, right in states:
                    count = int(((a == u) & (b == v)).sum())
                    transitions.append((row["condition"], left, right, count))
        table(folder / "transitions.csv", f"condition {labels[0]} {labels[1]} count", transitions)
    if labels == ("gaussian", "trilinear"):
        from visualization.e1b import plot_changes
        plot_changes(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), xy, base, old, new, folder)
    if labels == ("trilinear", "clipping"):
        save_clipping_details(folder, xy, before, after)


def save_clipping_details(folder, xy, before, after):
    """Verify the sole change from V2 to V3, and show the most peaked original descriptor."""
    capped = np.minimum(before, CLIP_LIMIT)
    expected = capped / np.linalg.norm(capped, axis=1, keepdims=True)
    if not np.allclose(expected, after, rtol=1e-12, atol=1e-14):
        raise ValueError("V3 differs from V2 beyond clipping")
    counts = (before > CLIP_LIMIT).sum(axis=1)
    table(folder / "components.csv", "i x y bins_capped peak_before peak_after",
          zip(range(len(xy)), *xy.T, counts, before.max(axis=1), after.max(axis=1), strict=True))
    if len(xy):
        i = int(before.max(axis=1).argmax())
        table(folder / "example.csv", "i bin before capped after",
              ((i, j, a, b, c) for j, (a, b, c) in enumerate(
                  zip(before[i], capped[i], after[i], strict=True))))
        from visualization.e1b import plot_clipping
        plot_clipping(folder, i, before[i], capped[i], after[i], CLIP_LIMIT)


COMPONENTS = ("gaussian_weighting", "trilinear", "clipping")


def removal_settings(full):
    """Each comparison starts from V3. Never accumulate removals."""
    if not all(getattr(full, field) for field in COMPONENTS):
        raise ValueError("The reference must enable all three descriptor improvements")
    return {field: replace(full, **{field: False}) for field in COMPONENTS}


def run_ablation(root, frame, image, full_cfg, final):
    folder = root / "results/experiments/E1b/ablation"
    folder.mkdir(parents=True, exist_ok=True)
    base, outcomes, xy, targets, _ = final
    comparisons, means = [], []
    selected = list(targets)
    variants = {}
    for removed, cfg in removal_settings(full_cfg).items():
        name = "without_" + removed
        rows, states, xy_new, hits, _ = run_version(root, frame, image, name, cfg, parent=folder)
        if not np.array_equal(xy, xy_new):
            raise ValueError(f"{name} changed original keypoints")
        variants[name] = rows
        selected.extend(hits)
        changes = compare_version(base, rows, outcomes, states, np.ones(len(xy), dtype=bool),
                                  ("final", "without"))
        for before, after, change in zip(base, rows, changes, strict=True):
            if any(before[k] != after[k] for k in ("detected_copy", "valid_copy", "with_candidate")):
                raise ValueError(f"{name} changed keypoint coverage")
            comparisons.append(dict(removed=removed, **change))
        pp = [r["delta_pp"] for r in changes]
        means.append(dict(removed=removed, conditions=len(changes),
                          mean_delta_correct=sum(r["delta_correct"] for r in changes)/len(changes),
                          mean_delta_pp=None if None in pp else sum(pp)/len(pp)))

    for filename, data in (("comparison", comparisons), ("means", means)):
        table(folder / f"{filename}.csv", " ".join(data[0]), [r.values() for r in data])
    table(folder / "most_selected.csv", "version condition j x_copy y_copy matches wrong", selected)
    from visualization.e1b import plot_ablation
    plot_ablation(comparisons, folder)
    return variants


def run_e1b(root, frame, image):
    full_cfg = Settings(gaussian_weighting=True, trilinear=True, clipping=True)
    versions = [
        ("baseline", Settings()),
        ("gaussian", Settings(gaussian_weighting=True)),
        ("trilinear", Settings(gaussian_weighting=True, trilinear=True)),
        ("clipping", full_cfg),
    ]
    variants = {}
    previous = None
    for name, cfg in versions:
        current = run_version(root, frame, image, name, cfg)
        variants[name] = current[0]
        if previous is not None:
            folder = root / "results/experiments/E1b" / name
            save_comparison(folder, previous, current, (previous_name, name), image)
        previous, previous_name = current, name
    variants.update(run_ablation(root, frame, image, full_cfg, previous))
    folder = root / "results/experiments/E1b"
    table(folder / "summary.csv", "version condition correct matches precision",
          ([name, row["condition"], row["correct"], row["matches"], row["precision"]]
           for name, rows in variants.items() for row in rows))
    from visualization.e1b import plot_errors
    plot_errors(folder, image)
    print(f"E1b output: {folder}")
