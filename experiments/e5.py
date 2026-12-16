"""E5. Count unassigned pixel centers inside each projected frame before blending."""
from itertools import product

import numpy as np

from src.outputs import canvas_record, save_json, save_png, table
from src.pipeline import run_pipeline, Settings
from src.warping import warp_image

MODES = tuple(product(("forward", "inverse"), ("nearest", "bilinear")))
REFERENCE = 1


def footprint(corners, shape):
    """Intersect four closed half-planes. No sampled colors or warp masks are used."""
    p = np.asarray(corners, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("Expected four finite projected image corners")
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    x0, y0 = np.maximum(np.floor(p.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(p.max(axis=0)).astype(int)+1, [width, height])
    if x0 >= x1 or y0 >= y1:
        return mask
    roi = mask[y0:y1, x0:x1]
    roi[:] = True
    y, x = np.ogrid[y0:y1, x0:x1]
    cx, cy = p.mean(axis=0)
    for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, axis=0)):
        dx, dy = bx-ax, by-ay
        sign = np.sign(dx*(cy-ay)-dy*(cx-ax))
        if sign == 0:
            raise ValueError("Degenerate frame footprint")
        # Signed perpendicular distance >= 0, with a 1e-9 px roundoff tolerance.
        roi &= sign*(dx*(y-ay)-dy*(x-ax)) >= -1e-9*np.hypot(dx, dy)
    return mask


def hole_mask(inside, valid):
    if inside.shape != valid.shape or inside.dtype != bool or valid.dtype != bool:
        raise ValueError("Expected two Boolean masks on the same canvas")
    return inside & ~valid


def summarize(rows, nframes):
    summary = []
    for direction, method in MODES:
        group = [r for r in rows if (r["direction"], r["method"]) == (direction, method)]
        if [r["frame"] for r in group] != list(range(nframes)):
            raise ValueError("Incomplete or repeated frame measurements")
        area = sum(r["area_px"] for r in group)
        holes = sum(r["holes"] for r in group)
        summary.append(dict(direction=direction, method=method,
                            **{f"frame_{r['frame']:03}": r["holes"] for r in group},
                            total_holes=holes, area_px=area, hole_fraction=holes/area))
    return summary


def collect(root, frames, images):
    if len(images) < 2 or len(frames) != len(images):
        raise ValueError("E5 needs at least two Set 1 frames")
    cfg = Settings()
    result = run_pipeline(images, "sift", until="chaining", reference_index=REFERENCE, settings=cfg)
    if result.failure:
        raise ValueError(result.failure)
    c = result.canvas
    shape = c.height, c.width
    if c.height*c.width > 30_000_000:
        raise ValueError("Unexpected Set 1 canvas size. Check the chained homographies.")
    out = root / "results/experiments/E5"
    dest = out / "tables"
    for name in ("tables", "figures", "masks"):
        (out/name).mkdir(parents=True, exist_ok=True)
    save_json(out/"canvas.json", canvas_record(result, frames))
    save_json(out/"config.json", dict(command="python main.py --experiment E5", dataset="set1",
              frames=frames, detector="sift", descriptor="V0", contrast=cfg.contrast_threshold,
              sigma0=cfg.sigma0, octaves=cfg.octaves, scales=cfg.scales, ratio=cfg.ratio,
              iterations=cfg.iterations, threshold_px=cfg.threshold, seed=cfg.seed,
              normalize=cfg.normalize, refit=cfg.refit, reference=REFERENCE, modes=MODES,
              blending=False, footprint="projected corner pixel centers, boundary included",
              total="sum over separate frame layers before blending",
              pairwise_H=[p.H.tolist() for p in result.pairs]))
    rows, examples = [], {}
    example_id = len(images)-1
    for i, (im, H, corners) in enumerate(zip(images, c.homographies, c.corners, strict=True)):
        inside = footprint(corners, shape)
        area = int(inside.sum())
        if not area:
            raise ValueError(f"Empty projected frame {i}")
        for direction, method in MODES:
            layer, valid = warp_image(im, H, shape, direction, method)
            holes = hole_mask(inside, valid)
            n = int(holes.sum())
            rows.append(dict(frame=i, direction=direction, method=method, area_px=area,
                             assigned_inside=area-n, holes=n, hole_fraction=n/area,
                             assigned_outside=int((valid & ~inside).sum())))
            save_png(out/"masks"/f"{i:03}_{direction}_{method}.png", holes.astype(np.uint8)*255)
            if i == example_id:
                examples[direction, method] = (layer, holes)
            print(f"{i:03}  {direction:7}  {method:8}   {n:>9,} / {area:,}   {n/area:.3%}", flush=True)
    summary = summarize(rows, len(images))
    for name, data in [("frames", rows), ("summary", summary)]:
        table(dest/f"{name}.csv", " ".join(data[0]), (row.values() for row in data))
    return out, summary, examples, inside


def run_e5(root, frames, images):
    from visualization.e5 import draw_results
    out, summary, examples, inside = collect(root, frames, images)
    draw_results(out, summary, examples, inside, len(images)-1)
    print(f"E5 output: {out}")
