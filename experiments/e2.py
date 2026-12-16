"""E2. 동일한 SIFT 기술자에서 Lowe 비율 기준만 바꾸고 각 쌍의 H를 다시 구한다."""
from dataclasses import asdict
import math
from statistics import mean

import cv2
import numpy as np

from src.outputs import save_json, table
from src.pipeline import Settings, extract_features, match_pair, estimate_pair
from visualization.e2 import plot_matches, plot_summary, plot_table

RATIOS = (None, 0.6, 0.75, 0.9)
CONFIDENCE = 0.99
SAMPLE_SIZE = 28


def required_iterations(inliers, matches, confidence=CONFIDENCE):
    """인라이어 4개가 한 번 이상 뽑힐 확률 기준의 근사치. 실제 반복 수와 구분한다."""
    if not 0 <= inliers <= matches or not 0 < confidence < 1:
        raise ValueError("Invalid inlier counts or confidence")
    if inliers < 4:
        return None
    if inliers == matches:
        return 1
    w = inliers / matches
    return math.ceil(math.log1p(-confidence) / math.log1p(-w**4))


def save_rows(path, rows):
    table(path, " ".join(rows[0]), [r.values() for r in rows])


def summarize(rows):
    """비율은 합계에서 계산하고 반복 수는 프레임 쌍별 추정치의 산술평균을 구한다."""
    result = []
    for label in dict.fromkeys(r["ratio"] for r in rows):
        group = [r for r in rows if r["ratio"] == label]
        matches = sum(r["matches"] for r in group)
        count = sum(r["inliers"] for r in group)
        n = [r["n99"] for r in group]
        result.append(dict(ratio=label, pairs=len(group), matches=matches,
                           inliers=count, outliers=matches-count,
                           inlier_ratio=count/matches if matches else None,
                           mean_n99=mean(n) if None not in n else None))
    return result


def removed_at_06(key, strict, base):
    # 매칭은 출발 기술자마다 최근접 후보가 하나씩이다. 판정은 0.75의 H로 고정한다.
    removed = ~np.isin(base.matches[:, 0], strict.matches[:, 0])
    return dict(pair=key, removed=int(removed.sum()),
                inliers_at_075_removed=int((removed & base.inliers).sum()),
                outliers_at_075_removed=int((removed & ~base.inliers).sum()),
                inliers_at_075_kept=int((~removed & base.inliers).sum()),
                inliers_at_06=int(strict.inliers.sum()))


def measure(key, label, pair, settings, order, dest):
    m = len(pair.matches)
    if m < 4:
        raise ValueError(f"{key} ratio {label}: too few matches ({m}) for RANSAC")
    estimate_pair(pair, settings)
    n = int(pair.inliers.sum())
    i, j = pair.matches.T
    sample = np.argsort(order[i])[:SAMPLE_SIZE]
    marked = np.zeros(m, dtype=int)
    marked[sample] = 1
    table(dest / f"{key}_{label}.csv",
          "i j x y u v d1 d2 ratio error_px inlier plotted",
          zip(i, j, *pair.src.T, *pair.dst.T, *pair.neighbors["distances"][i].T,
              pair.neighbors["ratios"][i], pair.errors, pair.inliers.astype(int), marked))
    row = dict(pair=key, ratio=label, matches=m, inliers=n, outliers=m-n,
               inlier_ratio=n/m, n99=required_iterations(n, m),
               best_iteration=pair.models["best_iteration"],
               valid_samples=pair.models["valid_samples"], iterations=pair.models["iterations"])
    return row, sample


def run_e2(root, frames, images):
    if len(images) < 2 or len(images) != len(frames):
        raise ValueError("E2 requires at least two matching frame records and images")
    settings = Settings()
    out = root / "results" / "experiments" / "E2"
    tables, figures, details = (out / name for name in ("tables", "figures", "matches"))
    for folder in (tables, figures, details):
        folder.mkdir(exist_ok=True, parents=True)

    features = [extract_features(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), "sift", settings)
                for im in images]
    config = {k: v for k, v in asdict(settings).items() if k not in
              ("ratio", "threshold_ratio", "nms_size", "direction", "interpolation", "band_width")}
    save_json(out / "config.json", dict(command="python main.py --experiment E2",
              dataset="set1", frames=frames, detector="sift", descriptor="V0",
              settings=config, ratios=RATIOS, confidence=CONFIDENCE, sample_size=4,
              n99="ceil(log(1-p) / log(1-w^4)), final inlier fraction w, per pair",
              plot_max_matches=SAMPLE_SIZE, plot_seed=settings.seed, plot_order="by source rank"))
    rows, lost, models = [], [], {}
    for k, (a, b) in enumerate(zip(features, features[1:])):
        key = f"{k:03}_{k+1:03}"
        # 같은 출발점은 네 조건 모두 같은 무작위 순위로 표시한다.
        order = np.random.default_rng(settings.seed).permutation(len(a.xy))
        panels, pairs = [], {}
        models[key] = {}
        for ratio in RATIOS:
            label = "Off" if ratio is None else str(ratio)
            pair = pairs[ratio] = match_pair(a, b, ratio)
            row, sample = measure(key, label, pair, settings, order, details)
            rows.append(row)
            models[key][label] = dict(H=pair.H.tolist(), sample=pair.models["best_sample"].tolist())
            panels.append((row, pair.src[sample], pair.dst[sample], pair.inliers[sample]))
            print(f"{key} {label:>4}  {row['inliers']}/{row['matches']}  "
                  f"{row['inlier_ratio']:.2%}  N99={row['n99']}  "
                  f"best={row['best_iteration']}", flush=True)
        lost.append(removed_at_06(key, pairs[0.6], pairs[0.75]))
        plot_matches(figures / f"matches_{key}.png", images[k], images[k+1], panels)
    totals = summarize(rows)
    save_rows(tables / "pairs.csv", rows)
    save_rows(tables / "summary.csv", totals)
    save_rows(tables / "removed_at_06.csv", lost)
    save_json(out / "models.json", models)
    plot_summary(figures / "metrics.png", totals)
    plot_table(tables / "report.png", totals)
    print(f"E2 output: {out}")
