"""Set 1에서 warp_image 기본 동작만 확인한다. python -m visualization.warping"""
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.figure import Figure

from src.warping import warp_image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/frames/set1"
RESULTS = ROOT / "results"
KEY = "set1_ref_001"
FIGURES = RESULTS / "pipeline/06_warping" / KEY


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
    if image is None:
        raise ValueError(path)
    return image


def save_png(path, image):
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(path)
    path.write_bytes(data.tobytes())


def place_photo(fig, pixels, rect, label):
    x, y, w, h = rect
    fig.text(x, y+h+.008, label, size=13, weight="bold", color="#264056")
    ax = fig.add_axes(rect)
    # PNG의 알파는 워핑의 유효 범위다. 회색은 도표 배경에만 사용한다.
    ax.set_facecolor("#e5ebef")
    step = max(1, pixels.shape[1] // int(2400*w))
    ax.imshow(cv2.cvtColor(pixels[::step, ::step], cv2.COLOR_BGRA2RGBA))
    ax.set_xticks([])
    ax.set_yticks([])
    for edge in ax.spines.values():
        edge.set_visible(False)


def render(item):
    name = item["detector"].lower()
    ref = item["reference"]
    if ref != 1 or len(item["frames"]) != 4 or len(item["to_canvas"]) != 4:
        raise ValueError("Expected four Set 1 photos with reference 001")
    size = item["height"], item["width"]
    folder = FIGURES / name
    folder.mkdir(parents=True, exist_ok=True)
    overlay = np.zeros((*size, 4), np.uint8)
    fig = Figure(figsize=(12, 11))
    fig.text(.035, .957, f"낙산 성곽   /   {item['detector']}   /   기준 001",
             size=20, weight="bold", color="#152f43")
    fig.text(.035, .927, f"역방향 워핑   ·   양선형 보간   ·   공통 캔버스 {size[1]:,} × {size[0]:,} px",
             size=12, color="#476276")
    for i, fname in enumerate(item["frames"]):
        src = read_image(SOURCE / fname)
        if list(src.shape[:2]) != item["shapes"][i]:
            raise ValueError(fname)
        H = np.asarray(item["to_canvas"][i], float)
        warped, valid = warp_image(src, H, size)
        if not valid.any():
            raise ValueError(f"Frame {i} has no projected pixels")
        if i == ref:
            np.testing.assert_allclose(H, item["translation"])
            x, y = H[:2, 2].astype(int)
            h, w = src.shape[:2]
            np.testing.assert_array_equal(warped[y:y+h, x:x+w], src)
            if not valid[y:y+h, x:x+w].all():
                raise ValueError("Reference frame was not fully mapped")
        layer = np.dstack((warped, valid.astype(np.uint8)*255))
        save_png(folder / f"frame_{i:03}.png", layer)
        overlay[valid] = layer[valid]
        rect = (.035+.48*(i%2), .691-.236*(i//2), .45, .19)
        place_photo(fig, layer, rect, f"{i:03}" + ("   기준 사진" if i == ref else ""))
        print(name, fname, "OK", flush=True)

    save_png(folder / "overlay.png", overlay)
    place_photo(fig, overlay, (.035, .023, .93, .39), "네 장 겹쳐 보기   /   블렌딩 전")
    fig.savefig(folder / "overview.png", dpi=155)
    fig.clear()

    # 기존 Chaining 미리보기와 같은 조건의 구현 점검. 비교 파일이 없어도 재실행 가능하다.
    old = RESULTS / "pipeline/05_chaining/previews/set1/ref_001" / f"{name}-all.png"
    equal = None
    if old.exists():
        equal = bool(np.array_equal(overlay, read_image(old, cv2.IMREAD_UNCHANGED)))
    print(name, "same as previous preview:", equal, flush=True)
    return dict(detector=name, width=size[1], height=size[0], reference_pixels_preserved=True,
                matches_previous_preview=equal)


def main():
    path = RESULTS / "pipeline/05_chaining/statistics" / f"{KEY}.json"
    items = json.loads(path.read_text(encoding="utf-8"))
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "AppleGothic")
                   if f in fonts), "sans-serif")
    with rc_context({"font.family": family}):
        checks = [render(item) for item in items]
    stats = RESULTS / "pipeline/06_warping/statistics"
    stats.mkdir(exist_ok=True, parents=True)
    record = dict(run="W02", reference=1, input_matrices=path.relative_to(ROOT).as_posix(),
                  direction="inverse", interpolation="bilinear", blending=False,
                  frames=items[0]["frames"], checks=checks)
    (stats / f"{KEY}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
