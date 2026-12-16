"""E7. Measure all adjacent pairs on a shared span of the Set 1 video."""
import json
from concurrent.futures import ThreadPoolExecutor
from visualization.checkpoints import Store
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from src.chaining import chain_homographies
from src.homography import project_points, reprojection_error
from src.outputs import save_json, table
from src.pipeline import Settings, extract_features, match_pair, estimate_pair

INTERVALS = (5, 15, 30, 60)
START = 60
END = 300


def inputs(root):
    """Use submitted JPEGs, or rebuild missing interval folders with the provided script."""
    files, groups, counts = {}, {}, {}
    video = Path("data/raw/set1/set1.mp4")
    for step in INTERVALS:
        folder = Path("data/frames/E7") / f"every_{step}"
        base = root / folder
        if not base.exists():
            if not (root/video).is_file():
                raise ValueError(f"Missing {folder}. Download Set 1 to {video} first.")
            cmd = [sys.executable, "provided/extract_frames.py", video.as_posix(),
                   "--set", "1", "--every", str(step), "-o", folder.as_posix()]
            if subprocess.run(cmd, cwd=root).returncode:
                raise ValueError(f"Frame extraction failed for {step}")
        meta = json.loads((base/"summary.json").read_text(encoding="utf-8-sig"))
        if (meta["set"] != 1 or meta["frames"] != 315 or meta["fps"] != 30
                or meta["selection"]["mode"] != f"every {step}"
                or [r["src_frame"] for r in meta["saved"]] != list(range(0,315,step))):
            raise ValueError(f"Unexpected Set 1 extraction in {folder}")
        counts[step] = len(meta["saved"])
        groups[step] = sample_ids(step)
        for item in meta["saved"]:
            i = item["src_frame"]
            path = base/item["file"]
            if not path.is_file():
                raise ValueError(f"Missing {path}")
            if i > END or 0 < i < START:
                continue
            if i in files and path.read_bytes() != files[i].read_bytes():
                raise ValueError(f"Source frame {i} differs across sets")
            files.setdefault(i, path)
    return files, groups, counts


def describe(path, cfg):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (720, 1280):
        raise ValueError(f"Invalid frame {path}")
    return extract_features(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), "sift", cfg)


def collect(files, groups, cfg):
    features = {}
    ids = sorted(files)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(describe, files[i], cfg) for i in ids]
        for i, job in zip(ids, jobs):
            features[i] = job.result()
            if i % 25 == 0:
                print(f"Described source frame {i}/{END}", flush=True)
    rows, matrices = [], {}
    for step, ids in groups.items():
        hs = []
        for i, j in zip(ids, ids[1:]):
            pair = match_pair(features[i], features[j], cfg.ratio)
            estimate_pair(pair, cfg)
            n = int(pair.inliers.sum())
            rows.append(dict(interval=step, src=i, dst=j, matches=len(pair.matches),
                             inliers=n, inlier_ratio=n/len(pair.matches)))
            hs.append(pair.H)
        matrices[step] = np.stack(hs)
        print(f"Interval {step}: {len(hs)} pairs", flush=True)
    return rows, matrices, features


def write_rows(path, rows):
    table(path, " ".join(rows[0]), (r.values() for r in rows))


def endpoint(hs):
    """Compose the forward maps into the last image, without rendering a canvas."""
    return chain_homographies(hs, reference_index=len(hs))[0]


def sample_ids(step):
    if step not in INTERVALS:
        raise ValueError("Unexpected interval")
    return list(range(START, END+1, step))


def pilot(features, cfg, out):
    """Separate diagnostic only. These pairs never enter the four chains."""
    rows, marks, links = [], [], {}
    for i, j in [(0,300),(0,240),(60,300),(0,120),(120,300),(0,180),(180,300)]:
        p = match_pair(features[i], features[j], cfg.ratio)
        try:
            estimate_pair(p, cfg)
        except (ValueError, np.linalg.LinAlgError):
            rows.append(dict(src=i,dst=j,matches=len(p.matches),inliers=0,unique_dst=0))
            continue
        a, b = p.src[p.inliers], p.dst[p.inliers]
        rows.append(dict(src=i,dst=j,matches=len(p.matches),inliers=len(a),
                         unique_dst=len(np.unique(b,axis=0))))
        links[i,j] = p.H
        if (i,j)==(0,300):
            marks.extend(dict(x=x,y=y,u=u,v=v) for (x,y),(u,v) in zip(a,b))
    write_rows(out/"tables/pilot.csv", rows)
    table(out/"tables/pilot_0_300_inliers.csv","x y u v",(r.values() for r in marks))
    edge = np.array([[1279,0],[1279,240],[1279,480],[1279,719]])
    projected = []
    for m in (120,180):
        if (0,m) in links and (m,300) in links:
            xy = project_points(edge,links[m,300] @ links[0,m])
            projected.extend([m,*a,*b] for a,b in zip(edge,xy))
    table(out/"tables/pilot_right_edge.csv","via x y projected_x projected_y",projected)


def prepare(root):
    files, groups, counts = inputs(root)
    cfg = Settings()
    out = root/"results/experiments/E7"
    for folder in ("tables","figures"):
        (out/folder).mkdir(parents=True,exist_ok=True)
    rows, matrices, features = collect(files, groups, cfg)
    write_rows(out/"tables/pairs.csv",rows)
    pilot(features,cfg,out)
    save_json(out/"homographies.json", {
        str(step): dict(frames=groups[step], pairwise=hs.tolist(),
                        H_60_300=endpoint(hs).tolist()) for step,hs in matrices.items()})
    save_json(out/"config.json", dict(command="python main.py --experiment E7",
              video="data/raw/set1/set1.mp4", fps=30, source_count=315, extracted=counts,
              input_size=[1280,720],start=START,end=END,intervals=INTERVALS,
              detector="sift",descriptor="V0",ratio=cfg.ratio,iterations=cfg.iterations,
              threshold_px=cfg.threshold,seed=cfg.seed,normalize=cfg.normalize,refit=cfg.refit,
              contrast_threshold=cfg.contrast_threshold,octaves=cfg.octaves,scales=cfg.scales,
              sigma0=cfg.sigma0, checkpoints="data/checkpoints/e7.json",
              score="mean of 5 Euclidean errors in frame 300 after forward composition",
              matching="direct pilot pairs excluded from chains and evaluation"))
    return out


def measure(hs, points):
    """All five manual marks are held out. No inlier test is applied to these errors."""
    points = np.asarray(points, dtype=float)
    if points.shape != (5, 4) or not np.isfinite(points).all():
        raise ValueError("Expected five complete manual pairs")
    H = endpoint(hs)
    src, target = points[:, :2], points[:, 2:]
    pred = project_points(src, H)
    errors = reprojection_error(src, target, H)
    if not np.isfinite(errors).all():
        raise ValueError("An endpoint projects to infinity")
    return pred, errors


def summarize(step, pairs, hs, points):
    ids = sample_ids(step)
    rows = [r for r in pairs if int(r["interval"]) == step]
    if ([(int(r["src"]), int(r["dst"])) for r in rows] != list(zip(ids,ids[1:]))
            or len(hs) != len(rows)):
        raise ValueError(f"Incomplete or unordered chain at interval {step}")
    counts = [int(r["inliers"]) for r in rows]
    pred, errors = measure(hs, points)
    summary = dict(interval=step, frames=len(ids), pairs=len(rows),
                   mean_inliers=float(np.mean(counts)), min_inliers=min(counts),
                   max_inliers=max(counts), mean_error_px=float(errors.mean()))
    detail = [dict(interval=step,point=i+1,x60=x,y60=y,x300=u,y300=v,
                   pred_x=px,pred_y=py,error_px=e)
              for i, ((x,y,u,v),(px,py),e) in enumerate(zip(points,pred,errors,strict=True))]
    return summary, detail


def manual(root):
    path = root/"data/checkpoints/e7.json"
    if not path.is_file():
        raise ValueError("Mark five pairs with python -m visualization.checkpoints --experiment E7")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8-sig"))
    Store(root,"E7").validate(data, complete=True)
    return np.asarray(data["60-300"]), sha256(raw).hexdigest()


def evaluate(root, out):
    import csv
    from visualization.e7 import draw_results
    points, signature = manual(root)
    with (out/"tables/pairs.csv").open(encoding="utf-8",newline="") as f:
        pairs = list(csv.DictReader(f))
    maps = json.loads((out/"homographies.json").read_text(encoding="utf-8"))
    summary, details = [], []
    for step in INTERVALS:
        hs = np.asarray(maps[str(step)]["pairwise"])
        row, scores = summarize(step, pairs, hs, points)
        summary.append(row)
        details.extend(scores)
        print(f"{step:2} frames   {row['pairs']:2} pairs   {row['mean_inliers']:.2f} inliers"
              f"   {row['mean_error_px']:.3f} px", flush=True)
    write_rows(out/"tables/summary.csv",summary)
    write_rows(out/"tables/points.csv",details)
    config = json.loads((out/"config.json").read_text(encoding="utf-8"))
    save_json(out/"config.json",dict(config,checkpoint_sha256=signature))
    draw_results(root,out,summary,pairs,details,points)
    print(f"E7 output: {out}")


def run_e7(root):
    if not (root/"data/checkpoints/e7.json").is_file():
        raise ValueError("Save data/checkpoints/e7.json with python -m visualization.checkpoints --experiment E7")
    evaluate(root, prepare(root))
