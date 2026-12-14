"""Lecture 6 pp.94–95. NumPy 최근접 이웃 탐색과 Lowe의 비율 검사."""

import numpy as np


def match_descriptors(desc_a, desc_b, ratio=0.75, *, stages=None):
    """A에서 B로 향하는 (K, 2) 정수 인덱스 쌍을 A의 행 순서로 반환한다.

    각 행 (i, j)는 기술자와 함께 반환된 valid_xy_a[i], valid_xy_b[j]를 가리킨다.
    ratio=None이면 최근접 이웃만 사용한다. 양방향 확인이나 중복 제거는 하지 않는다.
    stages={}를 넘기면 탈락한 후보까지 포함해 A의 각 행에 대한 중간값을 제공한다.
    """
    a = np.asarray(desc_a, dtype=np.float64)
    b = np.asarray(desc_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or not a.shape[1]:
        raise ValueError("Expected (N, D) and (M, D) descriptors with D > 0")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Descriptors must be finite")
    if ratio is not None and not 0 < ratio <= 1:
        raise ValueError("ratio must be in (0, 1] or None")

    # 각 행에 1등, 2등을 기록한다. 후보가 없는 칸은 -1과 inf로 표시한다.
    neighbors = np.full((len(a), 2), -1, dtype=np.intp)
    distances = np.full((len(a), 2), np.inf)
    b2 = np.sum(b * b, axis=1)
    for start in range(0, len(a), 256):
        stop = min(start + 256, len(a))
        block = a[start:stop]
        # p.94. ||a-b||² = ||a||² + ||b||² - 2a·b. (N,M,D) 배열을 만들지 않는다.
        squared = np.sum(block * block, axis=1)[:, None] + b2 - 2 * (block @ b.T)
        rows = np.arange(len(block))
        for rank in range(min(2, len(b))):
            best = np.argmin(squared, axis=1)
            neighbors[start:stop, rank] = best
            # 비율 계산에는 제곱 거리가 아닌 실제 L2 거리를 쓴다.
            distances[start:stop, rank] = np.linalg.norm(block - b[best], axis=1)
            squared[rows, best] = np.inf

    # p.95. 후보 부족 및 0/0(동일한 최단 거리 0이 두 개)이면 비율 검사를 통과할 수 없다.
    d1, d2 = distances.T
    ratios = np.full(len(a), np.nan)
    np.divide(d1, d2, out=ratios, where=np.isfinite(d2) & (d2 > 0))
    keep = neighbors[:, 0] >= 0 if ratio is None else ratios < ratio
    if stages is not None:
        stages.update(neighbors=neighbors, distances=distances, ratios=ratios, keep=keep)
    return np.column_stack((np.flatnonzero(keep), neighbors[keep, 0]))
