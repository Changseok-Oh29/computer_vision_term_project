"""실행별 입력, 단계별 수치, 최종 이미지. 렌더링을 끈 경우에도 동일한 통계를 저장한다."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .homography import project_points
from .pipeline import STEPS


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.split())
        writer.writerows(rows)


def save_png(path, pixels):
    ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def stage_dir(folder, stage):
    out = folder / f"{STEPS.index(stage)+1:02}_{stage}"
    out.mkdir(exist_ok=True, parents=True)
    return out


def save_features(folder, frames, result):
    dest = stage_dir(folder, "detection")
    counts, descriptions = [], []
    for item, f in zip(frames, result.features, strict=True):
        filename = item["file"]
        info = f.detection
        rows = [filename, item["src_frame"], len(f.raw)]
        target = dest / (Path(filename).stem + ".csv")
        if result.detector == "harris":
            h, w = item["height"], item["width"]
            cells = (f.raw[:, 1]*8//h)*8 + f.raw[:, 0]*8//w
            rows += [info["peak"], info["threshold"], info["candidates_n"], len(np.unique(cells))]
            extra = "peak threshold candidate_pixels occupied_cells_of_64"
            table(target, "x y response", zip(*f.raw.T, info["scores"]))
        else:
            n = result.settings.octaves
            extra = " ".join(f"octave{i}" for i in range(n))
            rows += np.bincount(info["octave"], minlength=n).tolist()
            table(target, "x y sigma octave level dog", zip(*f.raw.T, info["sigma"],
                  info["octave"], info["level"], info["response"]))
        counts.append(rows)
        if f.descriptors is not None:
            valid = stage_dir(folder, "description")
            norm_errors = np.abs(np.linalg.norm(f.descriptors, axis=1)-1)
            descriptions.append([filename, len(f.raw), f.skipped["border"], f.skipped["flat"],
                                 len(f.xy), f.descriptors.shape[1],
                                 float(norm_errors.max()) if len(norm_errors) else None])
            table(valid / target.name, "descriptor_index detection_index x y",
                  zip(range(len(f.xy)), f.indices, *f.xy.T))
    table(dest / "summary.csv", "frame src_frame detected " + extra, counts)
    if descriptions:
        table(valid / "summary.csv", "frame detected border flat valid dimension max_norm_error",
              descriptions)


def save_matches(folder, result):
    dest = stage_dir(folder, "matching")
    rows = []
    for k, pair in enumerate(result.pairs):
        key = f"{k:03}_{k+1:03}"
        i, j = pair.matches.T
        a, b = result.features[k:k+2]
        rows.append([key, len(a.xy), len(b.xy), result.settings.ratio, len(i)])
        table(dest / f"{key}.csv", "i j x_a y_a x_b y_b d1 d2 ratio",
              zip(i, j, *pair.src.T, *pair.dst.T, *pair.neighbors["distances"][i].T,
                  pair.neighbors["ratios"][i]))
    table(dest / "summary.csv", "pair descriptors_a descriptors_b threshold matches", rows)


def pair_record(result, k, shape):
    """시각화와 통계 파일이 동일한 대응점, 모델, 오차를 사용한다."""
    a, b = result.features[k:k+2]
    p = result.pairs[k]
    cfg = result.settings
    i, j = p.matches.T
    errors = p.errors[p.inliers]
    n = len(errors)
    row = dict(pair=f"{k:03}_{k+1:03}", detector=result.name,
               detected_a=len(a.raw), detected_b=len(b.raw), valid_a=len(a.xy), valid_b=len(b.xy),
               ratio_cutoff=cfg.ratio, matches=len(i), inliers=n, outliers=len(i)-n,
               inlier_ratio=n/len(i), mean_inlier_px=float(errors.mean()) if n else None,
               median_inlier_px=float(np.median(errors)) if n else None,
               best_iteration=p.models["best_iteration"], valid_samples=p.models["valid_samples"],
               iterations=cfg.iterations, threshold=cfg.threshold, normalize=cfg.normalize,
               refit=cfg.refit, seed=cfg.seed)
    h, w = shape
    corners = [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]
    projected = project_points(corners, p.H)
    info = dict(row=row, H=p.H.tolist(), four_point_H=p.models["best_H"].tolist(),
                sample_ids=(p.models["best_sample"]+1).tolist(),
                projected_corners=projected.tolist() if np.isfinite(projected).all() else None)
    values = np.column_stack((np.arange(1, len(i)+1), i, j, p.src, p.dst,
                              p.neighbors["distances"][i], p.neighbors["ratios"][i],
                              p.models["best_inliers"], p.predicted, p.errors, p.inliers))
    return info, values


def save_models(folder, result, images):
    dest = stage_dir(folder, "ransac")
    rows = []
    for k, pair in enumerate(result.pairs):
        if pair.H is None:
            continue
        info, values = pair_record(result, k, images[k].shape[:2])
        row = info["row"]
        rows.append(row)
        key = row["pair"]
        save_json(dest / f"{key}.json", info)
        table(dest / f"{key}.csv",
              "id i j x y u v d1 d2 ratio four_point_inlier predicted_x predicted_y error_px inlier",
              ([int(v) if m in (0, 1, 2, 10, 14) else v for m, v in enumerate(r)] for r in values))
    if rows:
        table(dest / "summary.csv", " ".join(rows[0]), [row.values() for row in rows])


def canvas_record(result, frames):
    c = result.canvas
    return dict(detector=result.name, reference=result.reference, width=c.width, height=c.height,
                frames=[f["file"] for f in frames], shapes=[[f["height"], f["width"]] for f in frames],
                translation=c.translation.tolist(), to_reference=result.to_reference.tolist(),
                to_canvas=c.homographies.tolist(), corners=c.corners.tolist())


def save_canvas(folder, result, frames):
    dest = stage_dir(folder, "chaining")
    c = result.canvas
    save_json(dest / "canvas.json", canvas_record(result, frames))
    table(dest / "corners.csv", "frame corner canvas_x canvas_y",
          ([k, label, x, y] for k, corners in enumerate(c.corners)
           for label, (x, y) in zip(("TL", "TR", "BR", "BL"), corners)))
    rows = []
    for k, p in enumerate(result.pairs):
        a = project_points(p.src[p.inliers], c.homographies[k])
        b = project_points(p.dst[p.inliers], c.homographies[k+1])
        dist = np.linalg.norm(a - b, axis=1)
        if len(dist):
            rows.append([f"{k:03}_{k+1:03}", len(dist), np.median(dist), dist.mean(), dist.max()])
    table(dest / "inliers.csv", "pair inliers median_px mean_px max_px", rows)


def save_result(folder, result, images, frames):
    save_features(folder, frames, result)
    if result.pairs:
        save_matches(folder, result)
    if any(p.H is not None for p in result.pairs):
        save_models(folder, result, images)
    if result.canvas is not None:
        save_canvas(folder, result, frames)
    if result.masks:
        dest = stage_dir(folder, "warping")
        rows = []
        for k, (layer, mask) in enumerate(zip(result.warped, result.masks)):
            rows.append([frames[k]["file"], mask.shape[1], mask.shape[0], int(mask.sum())])
            if result.completed == "warping":
                save_png(dest / f"frame_{k:03}.png", np.dstack((layer, mask.astype(np.uint8)*255)))
        table(dest / "summary.csv", "frame width height valid_pixels", rows)
    if result.panorama is not None:
        dest = stage_dir(folder, "blending")
        rgba = np.dstack((result.panorama, result.valid.astype(np.uint8)*255))
        save_png(dest / "panorama.png", rgba)
        count = np.zeros(result.valid.shape, np.int32)
        for mask in result.masks:
            count += mask
        single_ok = True
        for layer, mask in zip(result.warped, result.masks):
            only = mask & (count == 1)
            single_ok &= np.array_equal(result.panorama[only], layer[only])
        save_json(dest / "checks.json", dict(width=rgba.shape[1], height=rgba.shape[0],
                  valid_pixels=int(result.valid.sum()), overlap_pixels=int((count > 1).sum()),
                  union_preserved=np.array_equal(result.valid, count > 0),
                  single_source_pixels_preserved=single_ok, band_width=result.settings.band_width))
