"""과제 §2.2 워핑. H는 원본 (x, y)에서 캔버스 (x', y')로 가는 변환이다."""

import numpy as np

from .chaining import transform_corners
from .homography import project_points


def _nearest(x):
    # 정확히 두 픽셀 사이이면 좌표가 큰 쪽을 택한다.
    return np.floor(x + 0.5).astype(np.intp)


def _neighbors(x, y):
    """강의 3 pp.26~30. 네 꼭짓점과 반대편 사각형의 면적을 반환한다."""
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    a, b = x - x0, y - y0
    yield x0,     y0,     (1 - a) * (1 - b)
    yield x0 + 1, y0,     a * (1 - b)
    yield x0,     y0 + 1, (1 - a) * b
    yield x0 + 1, y0 + 1, a * b


def _sample_coords(image, x, y):
    h, w = image.shape[:2]
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    if not np.all((0 <= x) & (x <= w-1) & (0 <= y) & (y <= h-1)):
        raise ValueError("Sample coordinates must be inside the image")
    return x, y


def sample_nearest(image, x, y):
    """강의 3 p.21. 원본 내부의 좌표마다 가장 가까운 픽셀을 반환한다."""
    x, y = _sample_coords(image, x, y)
    return image[_nearest(y), _nearest(x)]


def sample_bilinear(image, x, y):
    """원본 내부의 네 이웃을 가중합한다. 정수 영상도 보간 중에는 실수를 쓴다."""
    x, y = _sample_coords(image, x, y)
    h, w = image.shape[:2]
    result = np.zeros(x.shape + image.shape[2:], dtype=float)
    for ix, iy, weight in _neighbors(x, y):
        # 마지막 행·열에서 바깥 이웃의 가중치는 0이다. 인덱스만 경계에 맞춘다.
        pixels = image[np.minimum(iy, h-1), np.minimum(ix, w-1)]
        result += pixels * (weight[..., None] if image.ndim == 3 else weight)
    return result


def _prepare(image, H, canvas_shape, interpolation):
    image = np.asarray(image)
    if image.ndim not in (2, 3) or image.size == 0 or image.dtype.kind not in "uif":
        raise ValueError("Expected a nonempty numeric (h,w) or (h,w,c) image")
    if interpolation not in ("nearest", "bilinear"):
        raise ValueError("Use nearest or bilinear interpolation")
    shape = tuple(canvas_shape)
    if len(shape) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer))
                              or n <= 0 for n in shape):
        raise ValueError("Expected canvas_shape=(height, width) with positive integers")
    H = np.asarray(H, dtype=float)
    # Chaining과 동일한 무한선 검사. 유한한 투영의 외접 사각형만 계산한다.
    corners = transform_corners(image.shape, H)
    H = H / H[2, 2]  # transform_corners가 원점의 분모도 확인했다.
    height, width = map(int, shape)
    left, top = np.floor(corners.min(axis=0))
    right, bottom = np.ceil(corners.max(axis=0))
    rect = (max(0, int(left)), max(0, int(top)),
            min(width, int(right)+1), min(height, int(bottom)+1))
    output = np.zeros(shape + image.shape[2:], dtype=image.dtype)
    valid = np.zeros(shape, dtype=bool)
    return image, H, rect, output, valid


def _project_rows(H, rect):
    """좌표 배열의 메모리를 제한하려고 행 단위로 나누어 투영한다."""
    left, top, right, bottom = rect
    if right <= left or bottom <= top:
        return
    rows = max(1, 65536 // (right-left))
    for start in range(top, bottom, rows):
        y, x = np.mgrid[start:min(start+rows, bottom), left:right]
        points = np.column_stack((x.ravel(), y.ravel()))
        mapped = project_points(points, H)
        # 수치 오차로 정수점에 가중치가 거의 0인 이웃이 생기는 것을 방지한다.
        rounded = np.rint(mapped)
        mapped = np.where(np.abs(mapped-rounded) < 1e-9, rounded, mapped)
        yield x.ravel(), y.ravel(), mapped[:, 0], mapped[:, 1]


def _store(values, dtype):
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        values = np.rint(values)
        np.clip(values, limits.min, limits.max, out=values)
    return values.astype(dtype, copy=False)


def inverse_warp(image, H, canvas_shape, interpolation="bilinear"):
    """강의 7 pp.34~35. 목적지에서 H의 역행렬로 원본 위치를 찾는다."""
    image, H, rect, output, valid = _prepare(image, H, canvas_shape, interpolation)
    h, w = image.shape[:2]
    sample = sample_nearest if interpolation == "nearest" else sample_bilinear
    for col, row, x, y in _project_rows(np.linalg.inv(H), rect):
        inside = (0 <= x) & (x <= w-1) & (0 <= y) & (y <= h-1)
        dst = row[inside], col[inside]
        output[dst] = _store(sample(image, x[inside], y[inside]), image.dtype)
        valid[dst] = True
    return output, valid


def forward_warp(image, H, canvas_shape, interpolation="bilinear"):
    """강의 7 pp.31~33. 가장 가까운 한 점 또는 주변 네 점에 색을 보낸다."""
    image, H, rect, output, valid = _prepare(image, H, canvas_shape, interpolation)
    left, top, right, bottom = rect
    if right <= left or bottom <= top:
        return output, valid

    # 겹치는 원본 픽셀은 가중평균한다. 도달하지 않은 목적지 픽셀은 비워 둔다.
    roi = np.s_[top:bottom, left:right]
    total = np.zeros(output[roi].shape, dtype=float)
    weights = np.zeros(valid[roi].shape, dtype=float)
    h, w = image.shape[:2]
    for col, row, x, y in _project_rows(H, (0, 0, w, h)):
        # 일부만 캔버스에 걸치는 이웃도 보존한다.
        near = (x > left-1) & (x < right) & (y > top-1) & (y < bottom)
        x, y = x[near], y[near]
        colors = image[row[near], col[near]]
        if interpolation == "nearest":
            targets = [(_nearest(x), _nearest(y), np.ones_like(x))]
        else:
            targets = _neighbors(x, y)
        for ix, iy, weight in targets:
            keep = ((weight > 0) & (left <= ix) & (ix < right)
                    & (top <= iy) & (iy < bottom))
            dst = iy[keep]-top, ix[keep]-left
            k = weight[keep]
            # 반복 인덱스도 빠짐없이 더하기 위해 np.add.at을 사용한다.
            np.add.at(weights, dst, k)
            np.add.at(total, dst, colors[keep] * (k[:, None] if image.ndim == 3 else k))

    valid[roi] = weights > 0
    divisor = weights[..., None] if image.ndim == 3 else weights
    np.divide(total, divisor, out=total, where=divisor > 0)
    output[roi] = _store(total, image.dtype)
    return output, valid


def warp_image(image, H, canvas_shape, direction="inverse", interpolation="bilinear"):
    """원본 한 장을 캔버스에 투영하고 (warped, valid_mask)를 반환한다.

    H는 두 방향 모두 canvas.homographies[i], canvas_shape은 (높이, 너비).
    출력은 입력의 채널과 dtype을 유지한다. 값이 할당된 곳은 검은색도 True다.
    False인 곳은 0으로 두며 홀 집계, 채우기, 블렌딩은 수행하지 않는다.
    """
    if direction == "inverse":
        return inverse_warp(image, H, canvas_shape, interpolation)
    if direction == "forward":
        return forward_warp(image, H, canvas_shape, interpolation)
    raise ValueError("Use forward or inverse direction")
