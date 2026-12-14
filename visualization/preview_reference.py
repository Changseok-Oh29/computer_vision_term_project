"""Set 1 사진을 기준 좌표에 투영해 겹쳐 본다. python -m visualization.preview_reference --reference 0"""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.chaining import chain_homographies, compute_canvas, transform_corners

RESULTS = ROOT / "results"
SOURCE = ROOT / "data/frames/set1"
OUTPUT = RESULTS / "pipeline/05_chaining/previews/set1"
STATS = RESULTS / "pipeline/05_chaining/statistics"


def preview_geometry(shapes, G):
    """무한선을 지나는 프레임은 경계 계산에서만 뺀다. 사진 투영에는 포함한다."""
    bounded, metrics = [], []
    for i, ((h, w), H) in enumerate(zip(shapes, G)):
        xy = np.array([[0., 0.], [w-1, 0.], [w-1, h-1], [0., h-1]])
        den = xy @ H[2, :2] + H[2, 2]
        stretch = None
        crosses = bool(den.min() <= 0 <= den.max())
        if not crosses:
            bounded.append(i)
            corners = transform_corners((h, w), H)
            x, y = (corners - corners[0]).T
            area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
            stretch = float(area / ((w-1)*(h-1)))
        metrics.append(dict(frame=i, crosses_infinity=crosses,
                            denominator_corners=den.tolist(), area_ratio=stretch))
    canvas = compute_canvas([shapes[i] for i in bounded], G[bounded])
    return canvas, metrics


def inverse_overlay(frame, H, output, labels, index, tile_rows=48):
    """NumPy 역투영 및 양선형 보간. 유효한 픽셀만 시간 순서대로 덮어쓴다."""
    h, w = frame.shape[:2]
    height, width = labels.shape
    inv = np.linalg.inv(H)
    # 분모가 0인 선이 사진을 가로지르면 원본 중심을 포함하는 쪽만 표시한다.
    # 003 기준의 000에서는 좌상단이 중심 및 인접 사진과의 중첩부 반대쪽이다.
    center_w = H[2] @ [(w - 1) / 2, (h - 1) / 2, 1.]
    if center_w == 0:
        raise ValueError("Image center projects to infinity")
    if center_w < 0:
        inv = -inv
    X = np.arange(width, dtype=float)[None, :]
    for start in range(0, height, tile_rows):
        Y = np.arange(start, min(start+tile_rows, height), dtype=float)[:, None]
        a, b, c = inv
        z = c[0]*X + c[1]*Y + c[2]
        u = a[0]*X + a[1]*Y + a[2]
        v = b[0]*X + b[1]*Y + b[2]
        rows, cols = np.nonzero((z > 0) & (u >= 0) & (v >= 0) &
                                (u <= (w-1)*z) & (v <= (h-1)*z))
        if not len(rows):
            continue
        x = u[rows, cols] / z[rows, cols]
        y = v[rows, cols] / z[rows, cols]
        x0 = np.minimum(x.astype(int), w-2)
        y0 = np.minimum(y.astype(int), h-2)
        dx, dy = (x-x0)[:, None], (y-y0)[:, None]
        upper = (1-dx)*frame[y0, x0] + dx*frame[y0, x0+1]
        lower = (1-dx)*frame[y0+1, x0] + dx*frame[y0+1, x0+1]
        output[start+rows, cols, :3] = np.rint((1-dy)*upper + dy*lower).astype(np.uint8)
        output[start+rows, cols, 3] = 255
        labels[start+rows, cols] = index + 1


def save(path, pixels):
    success, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def render(name, ref, frames):
    folder = OUTPUT / f"ref_{ref:03}"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = []
    for i in range(len(frames)-1):
        path = RESULTS / "pipeline/04_ransac/statistics" / f"{name}_{i:03}_{i+1:03}.json"
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry["row"]["detector"].lower() != name or entry["row"]["pair"] != f"{i:03}_{i+1:03}":
            raise ValueError(path)
        pairs.append(entry["H"])
    G = chain_homographies(pairs, ref)
    shapes = [(f["height"], f["width"]) for f in frames]
    canvas, metrics = preview_geometry(shapes, G)
    clipped = any(m["crosses_infinity"] for m in metrics)
    M = canvas.translation @ G
    width, height = canvas.width, canvas.height
    tx, ty = canvas.translation[:2, 2].astype(int)
    print(name, ref, "preview", width, height, "clipped", clipped, flush=True)
    output = np.zeros((height, width, 4), np.uint8)
    labels = np.zeros((height, width), np.int32)
    for i, f in enumerate(frames):
        path = SOURCE / f["file"]
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != shapes[i]:
            raise ValueError(path)
        inverse_overlay(frame, M[i], output, labels, i)
        if i == 0 and name == "harris" and ref == len(frames)//2:
            save(folder / f"harris-000-to-{ref:03}.png", output)

    counts = np.bincount(labels.ravel(), minlength=len(frames)+1)[1:]
    for count, metric in zip(counts, metrics):
        metric["visible_pixels_after_overlay"] = int(count)
    print("visible output pixels", counts, flush=True)
    if not np.all(counts):
        print("Warning: a frame is fully covered or outside the preview")
    tag = "clipped" if clipped else "all"
    save(folder / f"{name}-{tag}.png", output)
    # 확대 사진은 결과 픽셀을 그대로 잘라낸다.
    left, right = (0, min(width, 3390)) if ref == 0 else (max(0, tx-1350), min(width, tx+1900))
    top, bottom = max(0, ty-215), min(height, ty+1000)
    save(folder / f"{name}-overlap.png", output[top:bottom, left:right])
    return dict(detector=name, reference=ref, frames=metrics,
                full_canvas=None if clipped else [width, height],
                preview_size=[width, height], preview_translation=canvas.translation.tolist(),
                overlap_xyxy=[int(v) for v in (left, top, right, bottom)],
                to_reference=G.tolist(), to_preview=M.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=int, default=0)
    ref = parser.parse_args().reference
    frames = json.loads((SOURCE/"summary.json").read_text(encoding="utf-8"))["saved"]
    if not 0 <= ref < len(frames):
        parser.error("Reference out of range")
    STATS.mkdir(parents=True, exist_ok=True)
    records = [render(name, ref, frames) for name in ("harris", "sift")]
    prefix = STATS / f"set1_ref_{ref:03}_preview"
    prefix.with_suffix(".json").write_text(json.dumps(records, indent=2, allow_nan=False), encoding="utf-8")
    with prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["detector", "ref", "full_width", "full_height", "preview_width", "preview_height",
                         "frame", "area_ratio", "crosses_infinity", "visible_pixels_after_overlay"])
        for item in records:
            for m in item["frames"]:
                writer.writerow([item["detector"], ref, *(item["full_canvas"] or [None,None]),
                                 *item["preview_size"], m["frame"], m["area_ratio"],
                                 m["crosses_infinity"], m["visible_pixels_after_overlay"]])


if __name__ == "__main__":
    main()
