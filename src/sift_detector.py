"""Lecture 6 pp.76–78, 과제 §2.2. Gaussian 피라미드와 DoG 극값 검출."""

import numpy as np

from .image_utils import as_gray_float, correlate2d
from .sift_descriptor import describe_sift


DEFAULT_CONTRAST_THRESHOLD = 0.025


def _smooth(image, sigma):
    """반사 패딩으로 폭과 높이를 유지한다. 2D Gaussian을 두 번의 1D 연산으로 분리한다."""
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma)**2)
    kernel /= kernel.sum()
    temp = correlate2d(image, kernel[None, :])
    return np.clip(correlate2d(temp, kernel[:, None]), 0, 1)


def gaussian_octaves(gray, octaves=3, scales=3, sigma0=1.6):
    """옥타브별 Gaussian 영상 (s+3, H, W)과 해당 해상도에서의 sigma를 생성한다."""
    image = as_gray_float(gray)
    if not isinstance(octaves, (int, np.integer)) or octaves < 2:
        raise ValueError("Use at least two octaves")
    if not isinstance(scales, (int, np.integer)) or scales < 1:
        raise ValueError("Expected a positive number of intervals")
    if not np.isfinite(sigma0) or sigma0 <= 0:
        raise ValueError("sigma0 must be finite and positive")
    # 마지막 옥타브에서도 한 축에 최소 3개 표본이 있어야 한다.
    if (min(image.shape) - 1) // 2**(int(octaves) - 1) < 2:
        raise ValueError("Each octave needs at least 3 pixels on both axes")

    # k = 2^(1/s). G[s]의 sigma는 G[0]의 두 배다.
    sigmas = sigma0 * 2**(np.arange(scales + 3) / scales)
    increments = np.sqrt(np.diff(sigmas**2))
    base = _smooth(image, sigma0)
    for _ in range(octaves):
        levels = np.empty((scales + 3, *base.shape), dtype=np.float64)
        levels[0] = base
        # 두 Gaussian을 연이어 적용하면 분산이 더해진다.
        for i, delta in enumerate(increments, start=1):
            levels[i] = _smooth(levels[i - 1], delta)
        yield levels, sigmas
        # 이미 평활화한 G[s]에서 2픽셀마다 하나씩 선택한다. 추가 블러는 없다.
        base = levels[scales, ::2, ::2].copy()


def dog_extrema(dog, contrast_threshold=DEFAULT_CONTRAST_THRESHOLD):
    """(층, y, x) 좌표를 반환한다. 26개 이웃이 없는 경계와 동점은 제외한다."""
    dog = np.asarray(dog, dtype=np.float64)
    if dog.ndim != 3 or min(dog.shape) < 3:
        raise ValueError("Expected DoG levels of shape (L,H,W) with L,H,W >= 3")
    if not np.isfinite(contrast_threshold) or contrast_threshold < 0:
        raise ValueError("contrast_threshold must be finite and nonnegative")
    center = dog[1:-1, 1:-1, 1:-1]
    strong = np.abs(center) > contrast_threshold
    maximum, minimum = strong.copy(), strong.copy()
    # 아래층 9개, 같은 층 8개, 위층 9개와 부호가 있는 DoG 값을 비교한다.
    n, h, w = center.shape
    for z, y, x in np.ndindex(3, 3, 3):
        if (z, y, x) == (1, 1, 1):
            continue
        neighbor = dog[z:z+n, y:y+h, x:x+w]
        maximum &= center > neighbor
        minimum &= center < neighbor
    return np.argwhere(maximum | minimum) + 1


def detect_sift(gray, *, octaves=3, scales=3, sigma0=1.6, contrast_threshold=DEFAULT_CONTRAST_THRESHOLD,
                stages=None):
    """검출한 (N, 2) xy와 (N,) sigma를 모두 원본 이미지 픽셀 단위로 반환한다.

    stages={}를 주면 각 검출점의 octave, level, response와 Gaussian 영상을 남긴다.
    D[i] = G[i+1] - G[i]의 대표 스케일은 G[i]의 sigma로 정의한다.
    """
    points, sizes, responses, octave_ids, level_ids = [], [], [], [], []
    pyramid = []
    for o, (levels, sigmas) in enumerate(gaussian_octaves(gray, octaves, scales, sigma0)):
        dog = np.diff(levels, axis=0)
        indices = dog_extrema(dog, contrast_threshold)
        level, y, x = indices.T
        factor = 2**o
        points.append(np.column_stack((x, y)) * factor)
        sizes.append(sigmas[level] * factor)
        if stages is not None:
            pyramid.append(levels)
            octave_ids.append(np.full(len(level), o, dtype=np.intp))
            level_ids.append(level)
            responses.append(dog[level, y, x])
        del dog

    xy = np.concatenate(points)
    sigma = np.concatenate(sizes)
    if stages is not None:
        stages.update(xy=xy, sigma=sigma, octave=np.concatenate(octave_ids),
                      level=np.concatenate(level_ids), response=np.concatenate(responses),
                      gaussian=pyramid, sigma0=sigma0)
    return xy, sigma


def detect_and_describe_sift(gray, *, stages=None, **params):
    """검출 스케일에서 기존 기술자를 계산하고 (M,2) 원본 좌표와 (M,128)을 반환한다.

    stages["indices"]는 기술자 행을 필터링 전 검출점 번호로 변환한다.
    """
    st = {} if stages is None else stages
    detect_sift(gray, stages=st, **params)
    return describe_at_scales(st)


def describe_at_scales(st, *, example=False, gaussian_weighting=False, trilinear=False,
                       clipping=False):
    """이미 검출한 점을 해당 Gaussian 층에서 기술한다. 피라미드를 다시 만들지 않는다."""
    xy, sigma = st["xy"], st["sigma"]
    st["skipped"] = {"border": 0, "flat": 0}
    vectors, retained = [], []
    for o, levels in enumerate(st["gaussian"]):
        factor = 2**o
        for i in range(1, len(levels) - 2):
            rows = np.flatnonzero((st["octave"] == o) & (st["level"] == i))
            if not len(rows):
                continue
            # 선택한 층은 이미 평활화되어 있다. 옥타브 내 상대 스케일만큼 표본 간격을 늘린다.
            spacing = sigma[rows[0]] / (factor * st["sigma0"])
            local_xy = xy[rows] / factor
            detail = {}
            _, desc = describe_sift(levels[i], local_xy, sigma=None, spacing=spacing,
                                    stages=detail, gaussian_weighting=gaussian_weighting,
                                    trilinear=trilinear, clipping=clipping)
            for key, count in detail["skipped"].items():
                st["skipped"][key] += count
            if example and len(desc) and "example" not in st:
                st["example"] = (detail, factor, spacing, len(desc))
            retained.append(rows[detail["indices"]])
            vectors.append(desc)
            del detail

    indices = np.concatenate(retained) if retained else np.empty(0, dtype=np.intp)
    descriptors = np.concatenate(vectors) if vectors else np.empty((0, 128))
    st["indices"] = indices
    return xy[indices], descriptors
