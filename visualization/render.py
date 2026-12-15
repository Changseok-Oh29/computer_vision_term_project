"""이미 계산한 결과만 사용한다. 이전 실행 폴더나 통계 파일에 의존하지 않는다."""
import base64
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure

from src.outputs import canvas_record, pair_record, stage_dir
from . import blending, chaining, description, detection_harris, detection_sift, matching, ransac, warping


def _style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ["Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR",
             "NanumGothic", "DejaVu Sans"]
    return rc_context({"font.family": [name for name in fonts if name in available],
                       "axes.unicode_minus": False})


def _points(folder, result, rgb):
    for start in range(0, len(rgb), 8):
        group = rgb[start:start+8]
        rows = (len(group)+1)//2
        fig = Figure(figsize=(14, rows*4.2), facecolor="#102333", layout="constrained")
        axes = fig.subplots(rows, 2, squeeze=False)
        for ax in axes.flat:
            ax.set_axis_off()
        for i, (ax, photo) in enumerate(zip(axes.flat, group), start):
            points = result.features[i].raw
            ax.imshow(photo)
            ax.scatter(*points.T, s=8, facecolors="none", edgecolors="#ffe54e", linewidth=.75)
            ax.set_title(f"{result.name}   /   Frame {i:03}   /   {len(points):,} points",
                         loc="left", weight="bold", color="white")
        fig.savefig(folder / f"points_{start:03}.png", dpi=135)
        fig.clear()


def render(folder, set_id, result, images, frames):
    """검출기별 그림. 영상 전체 크기의 레이어는 그림 저장 후 해제할 수 있다."""
    rgb = [im[:, :, ::-1] for im in images]
    first = result.features[0]
    with _style():
        dest = stage_dir(folder, "detection")
        _points(dest, result, rgb)
        stem = Path(frames[0]["file"]).stem
        path = dest / f"{stem}_stages.png"
        if result.detector == "harris":
            marked = detection_harris.draw_corners(images[0], first.raw)
            detection_harris.save_overview(path, images[0], marked, first.detection,
                                           first.detection["params"])
        else:
            detection_sift.plot_frame(rgb[0], first.detection, stem, path)
        if first.example is not None:
            path = stage_dir(folder, "description") / "descriptor.png"
            description.plot_example(images[0], first.example, path, result.name, set_id)
        if result.pairs:
            dest = stage_dir(folder, "matching")
            second = result.features[1]
            ratio = result.settings.ratio
            if len(first.xy) and len(second.xy) >= 2:
                matching.plot_candidates(*rgb[:2], first.xy, second.xy, result.pairs[0].neighbors,
                                         dest / "neighbors.png", set_id, ratio)
            for start in range(0, len(result.pairs), 3):
                pairs = [(rgb[i], rgb[i+1], p.src, p.dst)
                         for i, p in enumerate(result.pairs[start:start+3], start)]
                matching.plot_pairs(pairs, dest / f"pairs_{start:03}.png", set_id,
                                    result.name, ratio, start)
        if result.masks:
            warping.overview(result, stage_dir(folder, "warping") / "layers.png")
        if result.panorama is not None:
            rgba = np.dstack((result.panorama, result.valid.astype(np.uint8)*255))
            blending.overview(result.name, result.masks, rgba,
                              stage_dir(folder, "blending") / "overview.png", set_id, result.reference)


def _viewer(path, set_id, runs, pairs, frames, source):
    data = []
    for i, frame in enumerate(frames):
        file = source / frame["file"]
        item = dict(name=file.stem, image=base64.b64encode(file.read_bytes()).decode("ascii"))
        for run in runs:
            f = run.features[i]
            item[run.name] = dict(raw=f.raw.tolist(), valid=f.xy.tolist())
        data.append(item)
    html = Path(__file__).with_name("ransac_viewer.html").read_text(encoding="utf-8")
    html = html.replace("__SET__", str(set_id))
    html = html.replace("__METHODS__", "".join(f"<button>{r.name}</button>" for r in runs))
    html = html.replace("__PAIRS__", "".join(f"<option>{i:03} → {i+1:03}</option>"
                                             for i in range(len(pairs))))
    payload = json.dumps(dict(frames=data, pairs=pairs), allow_nan=False).replace("<", "\\u003c")
    path.write_text(html.replace("__DATA__", payload), encoding="utf-8")


def compare(folder, set_id, runs, images, frames, source):
    """선택한 검출기만 한 그림에 배치한다."""
    with _style():
        records = [canvas_record(r, frames) for r in runs if r.canvas is not None]
        if records:
            chaining.plot(records, stage_dir(folder, "chaining") / "canvas.png")
        models = [r for r in runs if r.pairs and all(p.H is not None for p in r.pairs)]
        if not models:
            return
        dest = stage_dir(folder, "ransac")
        pairs = []
        for k in range(len(images)-1):
            shape = images[k].shape[:2]
            pair = {}
            for run in models:
                info, values = pair_record(run, k, shape)
                if not np.isfinite(values).all() or info["projected_corners"] is None:
                    continue
                pair[run.name] = ransac.inspect_pair(info, values, run.pairs[k], shape)
            if pair:
                rgb = [im[:, :, ::-1] for im in images[k:k+2]]
                ransac.overview(k, rgb, pair, dest, set_id)
                ransac.examples(k, rgb, pair, dest, set_id)
            pairs.append(pair)
        # 뷰어의 좌표계는 제공된 두 세트의 1280×720 JPEG에 맞춰져 있다.
        if (all(im.shape[:2] == (720, 1280) for im in images)
                and all(len(p) == len(models) for p in pairs)
                and all(item["example_in"] is not None for p in pairs for item in p.values())):
            _viewer(dest / "index.html", set_id, models, pairs, frames, source)
