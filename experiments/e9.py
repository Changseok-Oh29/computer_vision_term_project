"""E9. Run the unchanged panorama pipeline, then inspect depth-dependent disagreement."""
from dataclasses import asdict

import numpy as np

from src.outputs import canvas_record, save_json, save_png, table
from src.pipeline import Settings, run_pipeline

# Chosen visually on the submitted Set 2 canvas after inspecting the warped views.
# Earlier layer, opening (left to right), front patch x and y. Same box for
# both views of the middle opening. The second box starts 125 rows lower.
REGIONS = [(1, 1, 2820, 535), (2, 2, 3640, 560), (3, 2, 3640, 560), (4, 3, 4400, 570)]
WIDTH, HEIGHT, OFFSET = 180, 90, 125


def pair_stats(pairs):
    rows = []
    for i, p in enumerate(pairs):
        count = len(p.matches)
        n = int(p.inliers.sum()) if p.inliers is not None else None
        rows.append(dict(left=i, right=i+1, matches=count, inliers=n,
                         inlier_ratio=n/count if count and n is not None else None))
    return rows


def compare_patch(a, b, mask_a, mask_b, box):
    """Mean absolute luma difference on common valid pixels before blending."""
    x, y, w, h = box
    if min(x,y) < 0 or min(w,h) < 1 or x+w > mask_a.shape[1] or y+h > mask_a.shape[0]:
        raise ValueError("Region outside the reference canvas")
    sl = np.s_[y:y+h, x:x+w]
    valid = mask_a[sl] & mask_b[sl]
    n = int(valid.sum())
    if n == 0:
        raise ValueError("No common pixels for this pair")
    delta = a[sl][valid].astype(float) - b[sl][valid].astype(float)
    return n, float(np.abs(delta @ [0.114,0.587,0.299]).mean())


def compare_regions(result, stats):
    regions = []
    for i, opening, x, y in REGIONS:
        row = dict(**stats[i], opening=opening, x=x, front_y=y, inside_y=y+OFFSET,
                   width=WIDTH, height=HEIGHT)
        for key in ("front","inside"):
            box = (x,row[key+"_y"],WIDTH,HEIGHT)
            n, score = compare_patch(result.warped[i],result.warped[i+1],
                                     result.masks[i],result.masks[i+1],box)
            row[key+"_pixels"] = n
            row[key+"_mae"] = score
        regions.append(row)
    return regions


def write_rows(path, rows):
    table(path, " ".join(rows[0]), (r.values() for r in rows))


def run_e9(root, frames, images):
    from visualization.e9 import draw_results
    if len(images) != 7 or [f["src_frame"] for f in frames] != [0,89,189,294,396,503,599]:
        raise ValueError("Use the seven original Set 2 frames from summary.json")
    out = root/"results/experiments/E9"
    for folder in ("tables","figures","panoramas"):
        (out/folder).mkdir(parents=True,exist_ok=True)
    cfg = Settings(band_width=50)
    r = run_pipeline(images,"sift",reference_index=3,settings=cfg)
    save_json(out/"config.json",dict(command="python main.py --experiment E9",
              dataset="set2",frames=frames,reference=3,detector="sift",descriptor="V0",
              settings=asdict(cfg),completed=r.completed,failure=r.failure,
              pairwise_H=[None if p.H is None else p.H.tolist() for p in r.pairs],
              region_selection="Post hoc. Three visible wall openings, four adjacent pairs. "
                               "Coordinates in regions.csv are in the Set 2 canvas.",
              metric="Mean abs(0.299*dR+0.587*dG+0.114*dB), before blending, both masks valid. "
                     "Brightness units, not geometric error or disparity."))
    stats = pair_stats(r.pairs)
    if stats:
        write_rows(out/"tables/pairs.csv",stats)
    if r.failure:
        raise ValueError(f"Set 2 failed at {r.failure}. Diagnostics saved in {out}")
    save_json(out/"canvas.json",canvas_record(r,frames))
    save_png(out/"panoramas/set2.png",np.dstack((r.panorama,r.valid.astype(np.uint8)*255)))
    regions = compare_regions(r,stats)
    write_rows(out/"tables/regions.csv",regions)
    draw_results(out,r,regions)
    print(f"Set 2 canvas {r.canvas.width} x {r.canvas.height}, {len(stats)} pairs")
    for row in regions:
        print(f"{row['left']:03}-{row['right']:03}: {row['inlier_ratio']:.1%} inliers, "
              f"front {row['front_mae']:.2f}, inside {row['inside_mae']:.2f}")
    print(f"E9 output: {out}")
