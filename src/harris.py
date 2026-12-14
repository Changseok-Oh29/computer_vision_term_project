"""Lecture 6 pp. 53–60을 따른 단일 스케일 Harris 검출기 (E1a)."""

import numpy as np

from .image_utils import as_gray_float, compute_gradients, gaussian_blur


def compute_structure_tensor(ix, iy, size=7, sigma=1.5):
    """p.55. 대칭인 2×2 행렬 M을 세 개의 (H, W) 배열로 표현한다."""
    sxx = gaussian_blur(ix * ix, size, sigma)
    syy = gaussian_blur(iy * iy, size, sigma)
    sxy = gaussian_blur(ix * iy, size, sigma)
    return sxx, syy, sxy


def compute_harris_response(sxx, syy, sxy, alpha=0.04):
    """p.56. 고유값을 직접 계산하지 않고 R을 구한다."""
    det = sxx * syy - sxy**2
    trace = sxx + syy
    return det - alpha * trace**2


def non_maximum_suppression(response, size=5):
    """p.58. 양수인 지역 최댓값의 마스크. 동점이면 위쪽, 그다음 왼쪽 우선."""
    if size < 1 or size % 2 == 0:
        raise ValueError("NMS size must be a positive odd number")
    response = np.asarray(response, dtype=np.float64)
    h, w = response.shape
    radius = size // 2
    padded = np.pad(response, radius, mode="constant", constant_values=-np.inf)
    keep = response > 0
    # 모든 픽셀을 동시에 처리하고, 창 안에서 이웃의 위치만 바꾼다.
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            y, x = radius + dy, radius + dx
            neighbor = padded[y:y + h, x:x + w]
            if (dy, dx) < (0, 0):
                keep &= response > neighbor
            else:
                keep &= response >= neighbor
    return keep


def detect_harris(gray, *, gaussian_size=7, sigma=1.5, alpha=0.04,
                  threshold_ratio=0.05, nms_size=5, stages=None):
    """흑백 영상에서 (N, 2) 좌표 (x, y)와 (N,) 응답값을 반환한다.

    좌표는 provided/test_pairs.py의 규약을 따른다. 중간 결과가 필요한
    경우에만 stages에 빈 딕셔너리를 전달한다. 특징점 개수 제한은 없다.
    """
    if not 0 < alpha < 0.25 or not 0 <= threshold_ratio < 1:
        raise ValueError("Require 0 < alpha < 0.25 and 0 <= threshold_ratio < 1")
    image = as_gray_float(gray)

    # 1–3. 편미분, 구조 텐서, Harris 응답
    ix, iy = compute_gradients(image)
    sxx, syy, sxy = compute_structure_tensor(ix, iy, gaussian_size, sigma)
    response = compute_harris_response(sxx, syy, sxy, alpha)

    # 4. 최대 응답이 양수가 아니면 후보가 하나도 남지 않는다.
    threshold = threshold_ratio * max(0.0, response.max())
    candidates = np.where(response > threshold, response, 0.0)

    # 5. 주변 최댓값을 골라 NumPy의 (행, 열)을 (x, y)로 변환한다.
    keep = non_maximum_suppression(candidates, nms_size)
    y, x = np.nonzero(keep)
    xy = np.column_stack((x, y))
    scores = response[y, x]

    if stages is not None:
        stages["params"] = dict(gaussian_size=gaussian_size, sigma=sigma, alpha=alpha,
                                threshold_ratio=threshold_ratio, nms_size=nms_size)
        stages.update(gray=image, ix=ix, iy=iy, sxx=sxx, syy=syy, sxy=sxy,
                      response=response, threshold=threshold,
                      candidates=candidates, keep=keep)
    return xy, scores
