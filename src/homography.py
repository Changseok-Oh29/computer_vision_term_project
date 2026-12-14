"""NumPy DLT와 픽셀 단위 재투영 오차. H는 출발점에서 도착점으로 작용한다."""

import numpy as np


def _points(points):
    xy = np.asarray(points, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite (N, 2) coordinates")
    return xy


def _pairs(src_points, dst_points):
    src, dst = _points(src_points), _points(dst_points)
    if src.shape != dst.shape:
        raise ValueError("Source and destination counts must match")
    return src, dst


def normalize_points(points):
    """중심이 원점이고 평균 거리가 √2인 좌표와 3×3 변환 T를 반환한다."""
    xy = _points(points)
    if not len(xy):
        raise ValueError("Cannot normalize an empty array")
    center = xy.mean(axis=0)
    centered = xy - center
    distance = np.linalg.norm(centered, axis=1).mean()
    if distance <= 0:
        raise ValueError("Coincident points cannot be normalized")
    s = np.sqrt(2.0) / distance
    T = np.array([[s, 0, -s * center[0]],
                  [0, s, -s * center[1]],
                  [0, 0, 1]])
    return s * centered, T


def build_dlt_matrix(src_points, dst_points):
    """각 대응점의 x′, y′ 방정식을 두 행씩 쌓아 (2N, 9) 행렬을 만든다."""
    src, dst = _pairs(src_points, dst_points)
    p = np.column_stack((src, np.ones(len(src))))
    A = np.zeros((2 * len(src), 9))
    A[0::2, :3] = p
    A[1::2, 3:6] = p
    A[0::2, 6:] = -dst[:, 0:1] * p
    A[1::2, 6:] = -dst[:, 1:2] * p
    return A


def _check_four(xy):
    """네 점 중 세 점이 한 직선에 놓이는 경우와 중복점을 걸러 낸다."""
    p = np.column_stack((xy - xy.mean(axis=0), np.ones(4)))
    triples = p[[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
    area_tol = 64 * np.finfo(float).eps * np.ptp(xy, axis=0).max() ** 2
    if np.any(np.abs(np.linalg.det(triples)) <= area_tol):
        raise ValueError("Four-point DLT requires distinct points with no three collinear")


def compute_homography(src_points, dst_points, normalize=True):
    """N ≥ 4 쌍에서 출발 → 도착 H를 구한다. 퇴화한 입력은 ValueError로 알린다."""
    src, dst = _pairs(src_points, dst_points)
    if len(src) < 4:
        raise ValueError("DLT needs at least four correspondences")
    if len(src) == 4:
        _check_four(src)
        _check_four(dst)
    else:
        for xy in (src, dst):
            if np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
                raise ValueError("All points lie on a line or coincide")

    if normalize:
        src, T_src = normalize_points(src)
        dst, T_dst = normalize_points(dst)

    A = build_dlt_matrix(src, dst)
    # 8×9에서는 전체 Vt의 아홉 번째 행이 필요하다.
    _, singular, Vt = np.linalg.svd(A, full_matrices=(len(src) == 4))
    if singular[7] <= np.finfo(float).eps * max(A.shape) * singular[0]:
        raise ValueError("DLT matrix has rank below eight")
    H = Vt[-1].reshape(3, 3)
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular homography")
    if normalize:
        H = np.linalg.solve(T_dst, H @ T_src)

    # H[2, 2]가 0인 변환도 있으므로 그때는 절댓값이 가장 큰 계수를 쓴다.
    largest = H.flat[np.argmax(np.abs(H))]
    scale = H[2, 2] if abs(H[2, 2]) > 1e-12 * abs(largest) else largest
    return H / scale


def project_points(points, H):
    """(N, 2) 좌표를 투영한다. 무한원점은 (nan, nan)으로 표시한다."""
    xy = _points(points)
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or not np.any(H):
        raise ValueError("Expected a finite nonzero 3x3 matrix")
    p = np.column_stack((xy, np.ones(len(xy))))
    q = p @ H.T
    w = q[:, 2:3]
    tol = 8 * np.finfo(float).eps * (np.abs(p) @ np.abs(H[2]))
    out = np.full_like(xy, np.nan)
    np.divide(q[:, :2], w, out=out, where=np.abs(w) > tol[:, None])
    return out


def reprojection_error(src_points, dst_points, H):
    """대응점별 유클리드 거리(px)를 반환한다. 투영할 수 없으면 +inf다."""
    src, dst = _pairs(src_points, dst_points)
    errors = np.linalg.norm(project_points(src, H) - dst, axis=1)
    return np.where(np.isfinite(errors), errors, np.inf)
