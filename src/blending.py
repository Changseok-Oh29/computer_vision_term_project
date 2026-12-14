"""강의 7 p.36, 과제 §2.2와 E6. 공통 캔버스에서 왼쪽부터 선형 혼합한다."""

import numpy as np


def _check_width(band_width):
    if band_width is not None and (
        isinstance(band_width, bool)
        or not isinstance(band_width, (int, np.integer))
        or band_width < 0
    ):
        raise ValueError("band_width must be None or a nonnegative integer")


def _mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or mask.dtype != np.bool_:
        raise ValueError("Expected a nonempty 2D boolean valid_mask")
    return mask


def compute_alpha_map(mask1, mask2, band_width=None):
    """왼쪽 사진 I1의 가중치. mask1, mask2는 warp_image가 반환한 valid_mask다.

    각 행에서 처음과 마지막으로 겹치는 픽셀의 중심을 L, R로 정한다.
    None은 전체 폭, 0은 중앙에서 바로 전환, 양의 정수는 중앙 혼합 폭(px)이다.
    두 사진 모두 없는 곳은 α=0으로 두고 출력 유효 마스크에서 제외한다.
    """
    _check_width(band_width)
    left, right = _mask(mask1), _mask(mask2)
    if left.shape != right.shape:
        raise ValueError("Masks must share one canvas")

    alpha = left.astype(float)  # 왼쪽에만 있으면 1, 오른쪽에만 있으면 0
    overlap = left & right
    for y in np.flatnonzero(overlap.any(axis=1)):
        x = np.flatnonzero(overlap[y])
        start, end = int(x[0]), int(x[-1])
        center = (start + end) / 2
        if band_width == 0:
            # 중앙에 정확히 걸린 픽셀은 오른쪽 사진에서 선택한다.
            alpha[y, x] = x < center
        elif start == end:
            alpha[y, x] = 0.5
        else:
            span = end - start
            width = span if band_width is None else min(band_width, span)
            alpha[y, x] = np.clip(0.5 + (center - x) / width, 0., 1.)
    return alpha


def _layer(image, valid):
    image, valid = np.asarray(image), _mask(valid)
    if (image.ndim not in (2, 3) or not image.size or image.shape[:2] != valid.shape
            or image.dtype.kind not in "uif"):
        raise ValueError("Image and mask must have matching spatial dimensions")
    return image, valid


def blend_pair(image1, image2, mask1, mask2, band_width=None):
    """왼쪽 사진과 오른쪽 사진을 섞어 (합성 이미지, 유효 마스크)를 반환한다."""
    return blend_images((image1, image2), (mask1, mask2), band_width)


def blend_images(warped_images, valid_masks, band_width=None):
    """왼쪽부터 차례대로 합친다. 중간 계산은 실수이며 마지막에만 입력 dtype으로 복원한다.

    입력은 같은 크기와 dtype의 회색 또는 컬러 영상들이다. 유효한 검은 픽셀을
    보존하고 어떤 사진에도 속하지 않는 영역은 0과 False로 반환한다.
    """
    _check_width(band_width)
    layers = zip(warped_images, valid_masks, strict=True)
    try:
        first, mask = _layer(*next(layers))
    except StopIteration:
        raise ValueError("Need at least one warped image") from None

    valid = mask.copy()
    result = first.astype(float)
    result[~valid] = 0
    for image, mask in layers:
        image, mask = _layer(image, mask)
        if image.shape != first.shape or image.dtype != first.dtype:
            raise ValueError("Images must have the same shape and dtype")
        alpha = compute_alpha_map(valid, mask, band_width)
        # 새 사진만 있는 곳은 그대로 복사한다. 큰 캔버스에서는 행을 나눠 계산한다.
        for start in range(0, valid.shape[0], 64):
            rows = slice(start, start + 64)
            old, new = valid[rows], mask[rows]
            dst, src = result[rows], image[rows]
            only_new = new & ~old
            dst[only_new] = src[only_new]
            both = old & new
            a = alpha[rows][both]
            if result.ndim == 3:
                a = a[:, None]
            dst[both] = a * dst[both] + (1 - a) * src[both]
        valid |= mask
        del alpha

    if np.issubdtype(first.dtype, np.integer):
        np.rint(result, out=result)
    return result.astype(first.dtype, copy=False), valid
