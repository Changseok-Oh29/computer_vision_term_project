"""강의 7. 무작위 네 쌍에서 얻은 Homography를 전체 대응점으로 평가한다."""

import numpy as np

from .homography import compute_homography, reprojection_error


def ransac_homography(
    src_points, dst_points, iterations=500, threshold=3.0,
    normalize=True, refit=True, seed=42, *, stages=None,
):
    """출발 → 도착 H와 최종 H의 인라이어 마스크 (N,)를 반환한다.

    입력은 같은 순서로 정렬된 (N, 2) 픽셀 좌표 두 배열이다.
    iterations는 무효 표본을 포함한 추출 횟수다. threshold의 단위는 px이다.
    normalize는 각 DLT에 적용된다. refit은 최다 인라이어로 한 번 더 추정한다.
    stages={}를 넘기면 재추정 전의 모델, 표본, 인라이어와 반복 정보도 남긴다.
    """
    src = np.asarray(src_points, dtype=np.float64)
    dst = np.asarray(dst_points, dtype=np.float64)
    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or len(src) < 4:
        raise ValueError("Expected paired (N, 2) coordinates with N >= 4")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Coordinates must be finite")
    if isinstance(iterations, bool) or not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.integer, np.floating))
            or not np.isfinite(threshold) or threshold <= 0):
        raise ValueError("threshold must be a positive finite pixel distance")
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (normalize, refit)):
        raise ValueError("normalize and refit must be booleans")

    rng = np.random.default_rng(seed)
    best_H = None
    best_count = 0
    best_mean = np.inf
    valid_samples = 0

    for step in range(1, iterations + 1):
        sample = rng.choice(len(src), size=4, replace=False)
        try:
            H = compute_homography(src[sample], dst[sample], normalize=normalize)
        except (ValueError, np.linalg.LinAlgError):
            # 서로 다른 행을 골라도 좌표가 겹치거나 세 점이 일직선일 수 있다.
            continue

        errors = reprojection_error(src, dst, H)
        mask = errors < threshold
        count = int(mask.sum())
        if count < 4:
            continue
        valid_samples += 1
        if count < best_count:
            continue

        # 인라이어 수가 같을 때만 인라이어의 평균 오차로 비교한다.
        mean = errors[mask].mean()
        if count > best_count or mean < best_mean:
            best_H, best_inliers = H, mask
            best_count, best_mean = count, mean
            best_sample, best_iteration = sample, step

    if best_H is None:
        raise ValueError("RANSAC found no valid four-point model")

    if refit:
        H_final = compute_homography(
            src[best_inliers], dst[best_inliers], normalize=normalize
        )
        final_inliers = reprojection_error(src, dst, H_final) < threshold
    else:
        H_final = best_H
        final_inliers = best_inliers

    if stages is not None:
        stages.update(
            best_H=best_H.copy(), best_sample=best_sample,
            best_inliers=best_inliers.copy(), best_iteration=best_iteration,
            iterations=iterations, valid_samples=valid_samples,
        )
    return H_final, final_inliers
