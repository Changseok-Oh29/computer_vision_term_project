"""W02의 Set 1 실사진을 전체 폭으로 혼합한다. python -m visualization.blending"""
import json

import cv2
import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from visualization.warping import FIGURES as WARPED, KEY, RESULTS, read_image, save_png
from src.blending import blend_images, compute_alpha_map


FIGURES = RESULTS / "pipeline/07_blending" / KEY
PANORAMAS = RESULTS / "panoramas/set1/ref_001"
INK, GRAY, PAPER = "#142e42", "#466278", "#edf1f4"


def overview(name, masks, rgba):
    """첫 병합의 실제 겹침과 가중치를 같은 범위로 잘라 보여 준다."""
    a, b = masks[:2]
    area = a | b
    rows = np.flatnonzero(area.any(axis=1))
    cols = np.flatnonzero(area.any(axis=0))
    region = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    categories = a[region].astype(np.uint8) + 2*b[region]
    alpha = compute_alpha_map(a[region], b[region])
    alpha = np.ma.masked_where(~area[region], alpha)
    fig = Figure(figsize=(12, 10.5))
    fig.text(.04, .947, f"낙산 성곽   /   {name}   /   기준 001", size=21, color=INK, weight="bold")
    fig.text(.04, .908, "Set 1    ·    역방향 워핑과 양선형 보간    ·    중첩 영역 전체에서 선형 혼합",
             size=12, color=GRAY)
    fig.text(.04, .848, "①  000과 001의 유효 영역", size=14, color=INK, weight="bold")
    fig.text(.52, .848, "②  첫 병합에서 000의 가중치 α", size=14, color=INK, weight="bold")

    def panel(rect):
        ax = fig.add_axes(rect)
        ax.set_facecolor(PAPER)
        ax.set_xticks([])
        ax.set_yticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
        return ax

    colors = [PAPER, "#125994", "#bd581a", "#087866"]
    panel([.04, .582, .44, .25]).imshow(categories, cmap=ListedColormap(colors),
                                         vmin=0, vmax=3, interpolation="nearest")
    for x, k, label in ((.04, 1, "000만 유효"), (.186, 3, "두 장 겹침"), (.33, 2, "001만 유효")):
        fig.text(x, .549, "■ " + label, size=11.5, color=colors[k])
    panel([.52, .582, .44, .25]).imshow(alpha, cmap="gray", vmin=0, vmax=1)
    fig.text(.52, .549, "흰색  1  (000)", size=11.5, color=GRAY)
    fig.text(.74, .549, "회색  0.5", size=11.5, ha="center", color=GRAY)
    fig.text(.96, .549, "검은색  0  (001)", size=11.5, ha="right", color=GRAY)
    fig.text(.04, .486, "③  네 장을 차례로 혼합한 결과", size=14, color=INK, weight="bold")
    h, w = rgba.shape[:2]
    fig.text(.96, .486, f"{w:,} × {h:,} px", size=12, color=GRAY, ha="right")
    panel([.04, .05, .92, .418]).imshow(cv2.cvtColor(rgba[::2, ::2], cv2.COLOR_BGRA2RGBA))
    fig.savefig(FIGURES / f"{name.lower()}-overview.png", dpi=160)
    fig.clear()


def render(check, frames):
    name = check["detector"]
    shape = (check["height"], check["width"])
    images, masks = [], []
    for frame in frames:
        path = WARPED / name / frame.replace(".jpg", ".png")
        layer = read_image(path, cv2.IMREAD_UNCHANGED)
        if layer.shape != (*shape, 4) or not np.isin(layer[:, :, 3], [0, 255]).all():
            raise ValueError(f"Expected W02 colors and binary validity channel in {path}")
        images.append(layer[:, :, :3])
        masks.append(layer[:, :, 3] == 255)

    # PNG의 네 번째 채널은 valid_mask이다. 혼합 가중치는 두 마스크로 새로 구한다.
    panorama, valid = blend_images(images, masks, band_width=None)
    count = np.zeros(shape, np.uint8)
    for mask in masks:
        count += mask
    np.testing.assert_array_equal(valid, count > 0)
    for image, mask in zip(images, masks):
        exclusive = mask & (count == 1)
        np.testing.assert_array_equal(panorama[exclusive], image[exclusive])
    output = np.dstack((panorama, valid.astype(np.uint8) * 255))
    dest = PANORAMAS / f"{name}-blended.png"
    save_png(dest, output)
    overview("Harris" if name == "harris" else name.upper(), masks, output)
    print(name, "full overlap", shape[1], "x", shape[0], "OK", flush=True)
    return dict(detector=name, width=shape[1], height=shape[0],
                union_preserved=True, single_source_pixels_preserved=True,
                panorama=dest.relative_to(RESULTS).as_posix())


def main():
    source = RESULTS / "pipeline/06_warping/statistics" / f"{KEY}.json"
    run = json.loads(source.read_text(encoding="utf-8"))
    if run["reference"] != 1 or run["run"] != "W02" or len(run["frames"]) != 4:
        raise ValueError("Expected Set 1 W02 results for reference 001")
    FIGURES.mkdir(parents=True, exist_ok=True)
    PANORAMAS.mkdir(parents=True, exist_ok=True)
    stats = RESULTS / "pipeline/07_blending/statistics"
    stats.mkdir(parents=True, exist_ok=True)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic")
                   if f in fonts), "sans-serif")
    with rc_context({"font.family": family}):
        results = [render(check, run["frames"]) for check in run["checks"]]
    record = dict(run="B01", source="W02", reference=1, frames=run["frames"],
                  band_width=None, mode="whole_overlap", checks=results)
    (stats / f"{KEY}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
