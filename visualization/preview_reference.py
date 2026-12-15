"""무한선을 지나는 경우를 살펴보기 위한 별도 진단용 함수."""
import numpy as np
from src.chaining import compute_canvas, transform_corners


def preview_geometry(shapes, G):
    """무한선을 지나는 프레임은 경계 계산에서만 뺀다. 사진 투영에는 포함한다."""
    bounded, metrics = [], []
    for i, ((h, w), H) in enumerate(zip(shapes, G)):
        xy = np.array([[0., 0.], [w-1, 0.], [w-1, h-1], [0., h-1]])
        den = xy @ H[2, :2] + H[2, 2]
        stretch = None
        crosses = bool(den.min() <= 0 <= den.max())
        if not crosses:
            bounded.append(i)
            corners = transform_corners((h, w), H)
            x, y = (corners - corners[0]).T
            area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
            stretch = float(area / ((w-1)*(h-1)))
        metrics.append(dict(frame=i, crosses_infinity=crosses,
                            denominator_corners=den.tolist(), area_ratio=stretch))
    canvas = compute_canvas([shapes[i] for i in bounded], G[bounded])
    return canvas, metrics


def inverse_overlay(frame, H, output, labels, index, tile_rows=48):
    """NumPy 역투영 및 양선형 보간. 유효한 픽셀만 시간 순서대로 덮어쓴다."""
    h, w = frame.shape[:2]
    height, width = labels.shape
    inv = np.linalg.inv(H)
    # 분모가 0인 선이 사진을 가로지르면 원본 중심을 포함하는 쪽만 표시한다.
    # 003 기준의 000에서는 좌상단이 중심 및 인접 사진과의 중첩부 반대쪽이다.
    center_w = H[2] @ [(w - 1) / 2, (h - 1) / 2, 1.]
    if center_w == 0:
        raise ValueError("Image center projects to infinity")
    if center_w < 0:
        inv = -inv
    X = np.arange(width, dtype=float)[None, :]
    for start in range(0, height, tile_rows):
        Y = np.arange(start, min(start+tile_rows, height), dtype=float)[:, None]
        a, b, c = inv
        z = c[0]*X + c[1]*Y + c[2]
        u = a[0]*X + a[1]*Y + a[2]
        v = b[0]*X + b[1]*Y + b[2]
        rows, cols = np.nonzero((z > 0) & (u >= 0) & (v >= 0) &
                                (u <= (w-1)*z) & (v <= (h-1)*z))
        if not len(rows):
            continue
        x = u[rows, cols] / z[rows, cols]
        y = v[rows, cols] / z[rows, cols]
        x0 = np.minimum(x.astype(int), w-2)
        y0 = np.minimum(y.astype(int), h-2)
        dx, dy = (x-x0)[:, None], (y-y0)[:, None]
        upper = (1-dx)*frame[y0, x0] + dx*frame[y0, x0+1]
        lower = (1-dx)*frame[y0+1, x0] + dx*frame[y0+1, x0+1]
        output[start+rows, cols, :3] = np.rint((1-dy)*upper + dy*lower).astype(np.uint8)
        output[start+rows, cols, 3] = 255
        labels[start+rows, cols] = index + 1
