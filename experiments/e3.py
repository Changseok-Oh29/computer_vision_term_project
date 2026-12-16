"""E3. Evaluate four DLT variants against the same independent manual check points."""
from dataclasses import replace
from hashlib import sha256
import json

import cv2
import numpy as np

from src.homography import project_points, reprojection_error
from src.outputs import save_json, table
from src.pipeline import Settings, extract_features, match_pair, estimate_pair
from visualization.checkpoints import Store

METHODS = {"A": (False, False), "B": (True, False),
           "C": (False, True), "D": (True, True)}


def load_points(root):
    store = Store(root)
    if not store.target.exists():
        raise ValueError("Save your points first with python -m visualization.checkpoints")
    raw = store.target.read_bytes()
    points = json.loads(raw.decode("utf-8-sig"))
    store.validate(points, complete=True)
    return {k: np.asarray(points[k]) for k in store.keys}, sha256(raw).hexdigest()


def fit_models(pair, settings):
    # Each run yields both H from the best sample and H refitted to its consensus.
    models = {}
    for normalize in (False, True):
        estimate_pair(pair, replace(settings, normalize=normalize, refit=True))
        st = pair.models
        for name, (norm, refit) in METHODS.items():
            if norm != normalize:
                continue
            models[name] = dict(H=(pair.H if refit else st["best_H"]).tolist(),
                                sample=st["best_sample"].tolist(),
                                iteration=st["best_iteration"],
                                consensus=int(st["best_inliers"].sum()),
                                matches=len(pair.matches))
    return models


def evaluate(checks, H):
    src, dst = checks[:, :2], checks[:, 2:]
    predicted = project_points(src, H)
    errors = reprojection_error(src, dst, H)
    if not np.isfinite(errors).all():
        raise ValueError("A check point projects to infinity. No points were discarded.")
    return predicted, errors


def reductions(means):
    """Positive differences mean the added step reduced error, in pixels."""
    a, b, c, d = (means[name] for name in METHODS)
    return [a-c, b-d, a-b, c-d, ((a-c)+(b-d))/2, ((a-b)+(c-d))/2]


def run_e3(root, frames, images):
    from visualization.e3 import draw_results
    points, digest = load_points(root)
    if len(points)+1 != len(images) or len(images) != len(frames):
        raise ValueError("Frames and check points disagree")
    cfg = Settings()
    features = [extract_features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), "sift", cfg)
                for im in images]
    models, scores, detail, pairs = {}, {}, [], []
    for i, (key, checks) in enumerate(points.items()):
        pair = match_pair(features[i], features[i+1], cfg.ratio)
        models[key] = fit_models(pair, cfg)
        scores[key] = {}
        for name, (norm, refit) in METHODS.items():
            m = models[key][name]
            projected, errors = evaluate(checks, m["H"])
            scores[key][name] = float(errors.mean())
            pairs.append([key, name, norm, refit, m["matches"], m["iteration"],
                          m["consensus"], m["consensus"] if refit else 4, errors.mean()])
            for j, (row, pred, err) in enumerate(zip(checks, projected, errors, strict=True), 1):
                detail.append([key, name, j, *row, *pred, err])
        print(key, "  ".join(f"{k} {v:.6f} px" for k, v in scores[key].items()), flush=True)
    means = {name: float(np.mean([scores[k][name] for k in points])) for name in METHODS}
    print("Mean", means, flush=True)
    out = root / "results/experiments/E3"
    dest, figures = out / "tables", out / "figures"
    for folder in (dest, figures):
        folder.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", dict(command="python main.py --experiment E3", frames=frames,
              input="data/checkpoints/set1.json", sha256=digest, detector="sift", descriptor="V0",
              contrast=cfg.contrast_threshold, octaves=cfg.octaves, scales=cfg.scales,
              sigma0=cfg.sigma0, ratio=cfg.ratio, iterations=cfg.iterations, seed=cfg.seed,
              inlier_threshold_px=cfg.threshold, methods={
                  k: dict(normalize=n, refit=r) for k, (n, r) in METHODS.items()}))
    save_json(out / "models.json", models)
    table(dest / "points.csv", "pair method point x y u v projected_u projected_v error_px", detail)
    table(dest / "pairs.csv", "pair method normalize refit matches best_iteration "
          "consensus fit_count mean_error_px", pairs)
    table(dest / "summary.csv", "method normalize refit " +
          " ".join(f"pair_{k}_px" for k in points) + " mean_px",
          [[name, *opts, *(scores[k][name] for k in points), means[name]]
           for name, opts in METHODS.items()])
    table(dest / "effects.csv", "pair refit_A_C refit_B_D norm_A_B norm_C_D mean_refit mean_norm",
          [[k, *reductions(row)] for k, row in {**scores, "mean": means}.items()])
    draw_results(out, images, points, scores, means, models)
    print(f"E3 output: {out}")
