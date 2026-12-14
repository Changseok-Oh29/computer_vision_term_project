"""과제 §2.2 Chaining. H[i]는 프레임 i에서 i+1로 가는 열벡터 변환이다."""

from dataclasses import dataclass

import numpy as np

from .homography import project_points


@dataclass(frozen=True)
class CanvasGeometry:
    """픽셀 배열을 할당하지 않고 공통 출력 좌표계의 기하 정보만 보관한다."""

    width: int
    height: int
    translation: np.ndarray   # 기준 좌표 → 캔버스 좌표
    homographies: np.ndarray  # 각 원본 → 캔버스 좌표, (N, 3, 3)
    corners: np.ndarray       # 각 프레임의 캔버스 좌표, (N, 4, 2)


def _rescale(H):
    """동차행렬에 공통인 배율을 없애 긴 곱에서도 계수 크기를 관리한다."""
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("Expected a finite 3x3 homography")
    largest = H.flat[np.argmax(np.abs(H))]
    if largest == 0:
        raise ValueError("Zero homography")
    H = H / (H[2, 2] if abs(H[2, 2]) > 1e-12 * abs(largest) else largest)
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError("Singular or numerically degenerate homography")
    return H


def chain_homographies(pairwise_H, reference_index=None):
    """N-1개 인접 변환을 N개의 원본 → 기준 변환으로 연결한다.

    기준을 생략하면 N // 2를 사용한다. 한 장인 경우 입력은 빈 목록이다.
    반환한 G는 G[i] ∼ G[i+1] @ pairwise_H[i]를 만족한다.
    """
    pairs = [_rescale(np.asarray(H, dtype=float)) for H in pairwise_H]
    n = len(pairs) + 1
    r = n // 2 if reference_index is None else reference_index
    if isinstance(r, bool) or not isinstance(r, (int, np.integer)) or not 0 <= r < n:
        raise ValueError(f"reference_index must be an integer in [0, {n-1}]")
    r = int(r)
    G = np.empty((n, 3, 3), dtype=float)
    G[r] = np.eye(3)
    for i in range(r - 1, -1, -1):
        G[i] = _rescale(G[i + 1] @ pairs[i])
    for i in range(r + 1, n):
        G[i] = _rescale(G[i - 1] @ np.linalg.inv(pairs[i - 1]))
    return G


def transform_corners(image_shape, H):
    """(높이, 너비[, 채널])의 픽셀 중심을 좌상, 우상, 우하, 좌하 순서로 투영한다."""
    if len(image_shape) < 2:
        raise ValueError("Expected (height, width) or an image shape")
    h, w = image_shape[:2]
    if any(isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d <= 0 for d in (h, w)):
        raise ValueError("Image height and width must be positive integers")
    H = _rescale(np.asarray(H, dtype=float))
    xy = np.array([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]], dtype=float)

    # 동차 분모는 x,y의 일차식이다. 부호가 바뀌면 사각형 내부에서 0이 된다.
    denom = xy @ H[2, :2] + H[2, 2]
    if denom.min() <= 0 <= denom.max():
        raise ValueError("Projection crosses infinity within the image")
    corners = project_points(xy, H)
    if not np.isfinite(corners).all():
        raise ValueError("Non-finite corner projection")
    return corners


def compute_canvas(image_shapes, to_reference):
    """프레임별 shape와 원본 → 기준 행렬에서 모든 픽셀 중심을 포함할 경계를 구한다."""
    shapes = list(image_shapes)
    G = np.asarray(to_reference, dtype=float)
    if not shapes or G.shape != (len(shapes), 3, 3):
        raise ValueError("Need one 3x3 transform per image and at least one image")
    corners = np.stack([transform_corners(shape, H) for shape, H in zip(shapes, G)])

    # 두 끝 픽셀을 모두 포함한다. 예를 들어 [0, 1279]의 너비는 1280이다.
    left, top = map(int, np.floor(corners.min(axis=(0, 1))))
    right, bottom = map(int, np.ceil(corners.max(axis=(0, 1))))
    T = np.array([[1., 0., -left], [0., 1., -top], [0., 0., 1.]])
    return CanvasGeometry(right - left + 1, bottom - top + 1, T,
                          T @ G, corners + T[:2, 2])
