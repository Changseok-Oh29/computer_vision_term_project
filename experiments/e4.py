"""E4. Repeated RANSAC on fixed Set 1 matches."""
from dataclasses import replace
from itertools import product
from statistics import mean, pvariance

import cv2

from src.outputs import save_json, table
from src.pipeline import Settings, extract_features, match_pair, estimate_pair

ITERATIONS = (20, 100, 500)
THRESHOLDS = (1, 3, 10)
SEEDS = tuple(range(42, 52))


def fixed_pairs(images, cfg):
    if len(images) < 2:
        raise ValueError("E4 needs at least two frames")
    features = [extract_features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), "sift", cfg)
                for im in images]
    return {f"{i}-{i+1}": match_pair(a, b, cfg.ratio)
            for i, (a, b) in enumerate(zip(features, features[1:]))}


def measure(pairs, cfg, steps, tau, seeds):
    """Reuse exactly the same seed sequence at every setting. Count after refit."""
    records = []
    for run, seed in enumerate(seeds, 1):
        current = replace(cfg, iterations=steps, threshold=tau, seed=seed)
        for key, pair in pairs.items():
            estimate_pair(pair, current)
            info = pair.models
            records.append(dict(iterations=steps, tau_px=tau, run=run, seed=seed, pair=key,
                                matches=len(pair.matches), best_iteration=info["best_iteration"],
                                valid_samples=info["valid_samples"],
                                before_refit=int(info["best_inliers"].sum()),
                                inliers=int(pair.inliers.sum()),
                                H=pair.H.tolist(), sample=info["best_sample"].tolist()))
    return records


def summarize(records, keys, seeds):
    """Group a single setting by seed before taking variance across runs."""
    steps, tau = records[0]["iterations"], records[0]["tau_px"]
    counts = {}
    for row in records:
        key = row["seed"], row["pair"]
        if key in counts or (row["iterations"], row["tau_px"]) != (steps, tau):
            raise ValueError("Duplicate run or mixed settings")
        counts[key] = row["inliers"]
    if set(counts) != set(product(seeds, keys)):
        raise ValueError("Incomplete set of seeds and pairs")
    runs = []
    for run, seed in enumerate(seeds, 1):
        values = {k: counts[seed, k] for k in keys}
        runs.append(dict(iterations=steps, tau_px=tau, run=run, seed=seed,
                         **values, total=sum(values.values())))

    def stats(key):
        values = [r[key] for r in runs]
        return dict(iterations=steps, tau_px=tau, runs=len(values),
                    mean_inliers=mean(values), variance=pvariance(values),
                    minimum=min(values), maximum=max(values))

    return runs, stats("total"), [dict(pair=k, **stats(k)) for k in keys]


def write_rows(path, rows):
    table(path, " ".join(rows[0]), (r.values() for r in rows))


def collect(root, frames, images):
    cfg = Settings()
    pairs = fixed_pairs(images, cfg)
    out = root / "results/experiments/E4"
    dest = out / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    save_json(out / "config.json", dict(command="python main.py --experiment E4", dataset="set1",
              frames=frames, detector="sift", descriptor="V0", contrast=cfg.contrast_threshold,
              sigma0=cfg.sigma0, octaves=cfg.octaves, scales=cfg.scales, ratio=cfg.ratio,
              normalize=cfg.normalize, refit=cfg.refit, seeds=SEEDS,
              iterations=ITERATIONS, thresholds_px=THRESHOLDS,
              matches={k:len(p.matches) for k,p in pairs.items()},
              statistic="sum of final inliers over adjacent pairs per seed", ddof=0))
    detail, runs, summary, pair_summary, models = [], [], [], [], []
    for steps, tau in product(ITERATIONS, THRESHOLDS):
        rows = measure(pairs, cfg, steps, tau, SEEDS)
        totals, overall, individual = summarize(rows, tuple(pairs), SEEDS)
        for row in rows:
            models.append(dict(iterations=steps, tau_px=tau, seed=row["seed"], pair=row["pair"],
                               H=row.pop("H"), sample=row.pop("sample")))
        detail.extend(rows)
        runs.extend(totals)
        summary.append(overall)
        pair_summary.extend(individual)
        print(f"{steps:3} iterations   tau={tau:2} px   "
              f"mean={overall['mean_inliers']:.1f}   variance={overall['variance']:.2f}",
              flush=True)
    save_json(out / "models.json", models)
    write_rows(dest / "pairs.csv", detail)
    write_rows(dest / "runs.csv", runs)
    write_rows(dest / "summary.csv", summary)
    write_rows(dest / "pair_summary.csv", pair_summary)
    return out, summary, runs


def run_e4(root, frames, images):
    from visualization.e4 import draw_results
    out, summary, runs = collect(root, frames, images)
    draw_results(out, summary, runs)
    print(f"E4 output: {out}")
