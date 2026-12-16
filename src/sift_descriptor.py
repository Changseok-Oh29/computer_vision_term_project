"""Lecture 6 pp.86–91, 과제 §2.2 Description. 한 스케일씩 처리하는 SIFT 기본형."""

import numpy as np

from .image_utils import as_gray_float, compute_gradients, gaussian_blur


# 짝수 크기 창의 중심을 정확히 (x, y)에 놓는다. 양 끝은 -7.5, +7.5이다.
_AXIS = np.arange(16, dtype=np.float64) - 7.5
_U, _V = np.meshgrid(_AXIS, _AXIS)
_EPS = 1e-12

# Lowe (2004), §6.1. The aligned descriptor window spans 16 samples.
WINDOW_SIGMA = len(_AXIS) / 2
CLIP_LIMIT = 0.2
_GAUSSIAN = np.exp(-(_U**2 + _V**2) / (2 * WINDOW_SIGMA**2))


def _bilinear(array, x, y):
    """창 내부의 실수 좌표에서 네 이웃을 가중합한다. 호출 전에 경계를 검사한다."""
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, array.shape[1] - 1)
    y1 = np.minimum(y0 + 1, array.shape[0] - 1)
    tx, ty = x - x0, y - y0
    top = (1 - tx) * array[y0, x0] + tx * array[y0, x1]
    bottom = (1 - tx) * array[y1, x0] + tx * array[y1, x1]
    return (1 - ty) * top + ty * bottom


def sample_window(ix, iy, center, angle=0.0, spacing=1.0):
    """16×16 창의 각 위치를 입력 영상에 역으로 대응시킨다. 각도 단위는 라디안."""
    # 영상 좌표 x는 오른쪽, y는 아래쪽이므로 양의 각도는 화면에서 시계 방향이다.
    c, s = np.cos(angle), np.sin(angle)
    x = center[0] + spacing * (c * _U - s * _V)
    y = center[1] + spacing * (s * _U + c * _V)
    h, w = ix.shape
    if x.min() < 0 or x.max() > w - 1 or y.min() < 0 or y.max() > h - 1:
        return None

    # 방향각을 직접 보간하면 359도와 1도의 경계에서 오류가 생길 수 있다.
    gx, gy = _bilinear(ix, x, y), _bilinear(iy, x, y)
    magnitude = np.hypot(gx, gy)
    orientation = (np.arctan2(gy, gx) - angle) % (2 * np.pi)
    return magnitude, orientation


def _bin_index(angles, bins):
    """0도를 중심으로 가장 가까운 방향에 한 번만 투표한다. 마지막 칸 다음은 0번."""
    return np.floor(angles * (bins / (2 * np.pi)) + 0.5).astype(int) % bins


def dominant_orientation(magnitude, orientation):
    """p.87. 10도 간격의 36칸에 기울기 크기를 누적한다. 동점이면 첫 칸을 쓴다."""
    index = _bin_index(orientation, 36)
    hist = np.bincount(index.ravel(), weights=magnitude.ravel(), minlength=36)
    theta = int(hist.argmax()) * (2 * np.pi / 36)
    return theta, hist


# Cell centers are -6, -2, 2, 6 on the aligned grid. Each cell is four samples wide.
_CENTERS = np.arange(-6, 7, 4)
_SPATIAL = np.maximum(0.0, 1.0 - np.abs(_CENTERS[:, None] - _AXIS) / 4.0)


def trilinear_histograms(magnitude, orientation):
    """Lowe (2004), §6.1. Linear votes along x, y and circular orientation."""
    # A 337.5° sample is shared equally between 315° and 0°.
    pos = (orientation * (8 / (2 * np.pi))) % 8
    distance = np.abs(pos[..., None] - np.arange(8))
    angular = np.maximum(0.0, 1.0 - np.minimum(distance, 8.0 - distance))
    votes = magnitude[..., None] * angular
    # First x, then y. Contributions outside the 4×4 grid are discarded.
    along_x = np.einsum("yxk,cx->yck", votes, _SPATIAL)
    return np.einsum("ry,yck->rck", _SPATIAL, along_x)


def cell_histograms(magnitude, orientation, *, gaussian_weighting=False, trilinear=False):
    """p.90. 각 셀의 8방향 히스토그램을 만들며 E1b 옵션은 독립적으로 켠다."""
    if gaussian_weighting:
        magnitude = magnitude * _GAUSSIAN
    if trilinear:
        return trilinear_histograms(magnitude, orientation)
    # 16×16 픽셀을 [셀 행, 셀 열, 셀 내부 행, 셀 내부 열] 순서로 묶는다.
    bins = _bin_index(orientation, 8).reshape(4, 4, 4, 4).transpose(0, 2, 1, 3)
    weights = magnitude.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3)
    hist = np.zeros((4, 4, 8), dtype=np.float64)
    for k in range(8):
        hist[:, :, k] = (weights * (bins == k)).sum(axis=(2, 3))
    return hist


def describe_sift(gray, xy, *, sigma=1.5, spacing=1.0, stages=None,
                  gaussian_weighting=False, trilinear=False, clipping=False):
    """(유효 좌표 M×2, L2 정규화한 기술자 M×128)을 입력 순서대로 반환한다.

    gray는 2차원 uint8 또는 [0,1] 실수 영상, xy는 (x, y) 좌표 N×2이다.
    Harris는 고정 스케일 기본값을 쓴다. SIFT는 선택된 Gaussian 층별로
    해당 층의 영상과 좌표를 넘기고 sigma=None으로 추가 평활화를 끈다.
    spacing은 16×16 표본 간격을 해당 영상의 픽셀 단위로 지정한다.
    gaussian_weighting은 방향 정렬 후 128차원 기술자의 표본 기여도만 변경한다.
    clipping은 첫 L2 정규화 후 성분별 상한을 적용하고 다시 정규화한다.
    좌표와 spacing은 모두 입력 영상의 좌표계 기준이다.

    창이 경계를 넘거나 방향을 정할 수 없는 점은 제외한다. stages={}를
    전달하면 원래 인덱스, 방향, 정규화 전 히스토그램과 제외 사유를 남긴다.
    """
    image = as_gray_float(gray)
    xy = np.asarray(xy, dtype=np.float64)
    if xy.shape == (0,):
        xy = xy.reshape(0, 2)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite coordinates of shape (N, 2)")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive and finite")

    # p.86. 선택된 스케일의 영상에서 한 번만 미분한다.
    if sigma is not None:
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite, or None")
        radius = int(np.ceil(2 * sigma))
        image = gaussian_blur(image, 2 * radius + 1, sigma)
    ix, iy = compute_gradients(image)

    indices, vectors = [], []
    angles, peaks, cells = [], [], []
    skipped = {"border": 0, "flat": 0}
    for i, center in enumerate(xy):
        patch = sample_window(ix, iy, center, spacing=spacing)
        if patch is None:
            skipped["border"] += 1
            continue
        theta, hist36 = dominant_orientation(*patch)
        if hist36.max() <= _EPS:
            skipped["flat"] += 1
            continue

        # pp.88–89. 표본 위치를 회전하고 기울기에서도 대표 방향을 뺀다.
        aligned = sample_window(ix, iy, center, theta, spacing)
        if aligned is None:
            skipped["border"] += 1
            continue

        # pp.90–91. 위에서 아래로, 각 행은 왼쪽부터 16개 셀을 연결한다.
        hist = cell_histograms(*aligned, gaussian_weighting=gaussian_weighting,
                               trilinear=trilinear)
        vector = hist.ravel()
        norm = np.linalg.norm(vector)
        if norm <= _EPS:
            skipped["flat"] += 1
            continue
        indices.append(i)
        unit = vector / norm
        if clipping:
            # Lowe (2004) §6.1. Only the intermediate vector is capped.
            capped = np.minimum(unit, CLIP_LIMIT)
            unit = capped / np.linalg.norm(capped)
        vectors.append(unit)
        if stages is not None:
            angles.append(theta)
            peaks.append(hist36)
            cells.append(hist)

    indices = np.asarray(indices, dtype=np.intp)
    descriptors = np.asarray(vectors, dtype=np.float64).reshape(-1, 128)
    if stages is not None:
        stages.update(indices=indices, angles_rad=np.asarray(angles),
                      hist36=np.asarray(peaks).reshape(-1, 36),
                      cells=np.asarray(cells).reshape(-1, 4, 4, 8), skipped=skipped,
                      smoothed=image, ix=ix, iy=iy)
    return xy[indices], descriptors
