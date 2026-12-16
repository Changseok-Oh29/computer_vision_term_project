"""E6. Change only the width of the linear blend on the same four warped frames."""
from dataclasses import asdict
from hashlib import sha256

import numpy as np

from src.blending import blend_images, compute_alpha_map
from src.outputs import canvas_record, save_json, save_png, table
from src.pipeline import run_pipeline, Settings

WIDTHS = (0, 10, 50, 200, None)
# Canvas x, y, width, height. Both patches are inside the first overlap only.
PATCHES = {"A": (1252, 889, 120, 72), "B": (1252, 971, 120, 72)}


def patch(array, rect):
    x, y, w, h = rect
    return array[y:y+h, x:x+w]


def seam_columns(masks, rect):
    """First pixel taken from frame 001 in a hard cut, relative to the crop."""
    x, y, w, h = rect
    shared = masks[0] & masks[1]
    for m in masks[2:]:
        shared &= ~m
    if patch(shared, rect).shape != (h, w) or not patch(shared, rect).all():
        raise ValueError("E6 needs the original Set 1 overlap in both crops")
    # Derive the cut on the full rows. Cropping first would move its center.
    cut = compute_alpha_map(masks[0][y:y+h], masks[1][y:y+h], 0)[:, x:x+w]
    if not (cut[:, 0].all() and not cut[:, -1].any()):
        raise ValueError("The seam is outside the E6 crop")
    return np.argmin(cut, axis=1)


def intensity(bgr):
    return bgr @ np.array([0.114, 0.587, 0.299])


def seam_step(gray, columns):
    """Mean absolute brightness difference across the fixed hard-cut location."""
    rows = np.arange(len(gray))
    return float(np.abs(gray[rows, columns] - gray[rows, columns-1]).mean())


def neighbor_difference(gray):
    """Mean absolute difference over all horizontal and vertical neighbor pairs."""
    dx, dy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    return float((np.abs(dx).sum()+np.abs(dy).sum())/(dx.size+dy.size))


def run_e6(root, frames, images):
    from visualization.e6 import draw_results
    if len(images) != 4 or len(frames) != 4:
        raise ValueError("E6 uses the four submitted Set 1 frames")
    cfg = Settings(direction="inverse", interpolation="bilinear")
    r = run_pipeline(images, "sift", until="warping", reference_index=1, settings=cfg)
    if r.failure:
        raise ValueError(r.failure)
    out = root / "results/experiments/E6"
    for sub in ("figures", "tables", "panoramas"):
        (out/sub).mkdir(parents=True, exist_ok=True)
    save_json(out/"canvas.json", canvas_record(r, frames))
    fixed = asdict(cfg)
    fixed.pop("band_width")
    save_json(out/"config.json", dict(command="python main.py --experiment E6", dataset="set1",
              frames=frames, detector="sift", descriptor="V0", reference=1, settings=fixed,
              pairwise_H=[p.H.tolist() for p in r.pairs], widths_px=WIDTHS,
              full_width="null means whole row overlap", crop_xywh=PATCHES,
              intensity="0.299 R + 0.587 G + 0.114 B from output uint8",
              A="mean absolute step across the fixed 0 px seam in each row",
              B="mean absolute difference of all horizontal and vertical neighbor pairs"))
    cols = seam_columns(r.masks, PATCHES["A"])
    seam_columns(r.masks, PATCHES["B"])
    x, y, _, h = PATCHES["A"]
    table(out/"tables/seam.csv", "canvas_y last_left_x first_right_x",
          ((y+i, x+k-1, x+k) for i, k in enumerate(cols)))
    union = np.logical_or.reduce(r.masks)
    rows, panels = [], []
    for width in WIDTHS:
        name = str(width) if width is not None else "whole"
        pano, valid = blend_images(r.warped, r.masks, width)
        if not np.array_equal(valid, union):
            raise ValueError("Blending changed the valid footprint")
        save_png(out/f"panoramas/{name}.png", pano)
        a, b = [patch(pano, rect).copy() for rect in PATCHES.values()]
        key = sha256(a.tobytes()).hexdigest()
        step = seam_step(intensity(a), cols)
        detail = neighbor_difference(intensity(b))
        rows.append(dict(band=name, seam_step_A=step, neighbor_diff_B=detail,
                         a_sha256=key))
        panels.append((a, b))
        print(f"{name:>5}   A = {step:.2f}   B = {detail:.2f}", flush=True)
    table(out/"tables/summary.csv", " ".join(rows[0]), (r.values() for r in rows))
    draw_results(out, rows, panels, pano, PATCHES)
    print(f"E6 output: {out}")
