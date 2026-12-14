"""Harris와 SIFT에서 공통으로 쓸 흑백 영상 및 필터 연산."""

import numpy as np


def as_gray_float(gray):
    """2차원 uint8 또는 [0, 1] 실수 영상을 float64로 맞춘다."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("Expected a nonempty grayscale image of shape (H, W)")
    if gray.dtype == np.uint8:
        return gray.astype(np.float64) / 255.0
    if not np.issubdtype(gray.dtype, np.floating):
        raise TypeError("Use uint8 pixels or floating-point pixels in [0, 1]")
    if not np.isfinite(gray).all() or gray.min() < 0 or gray.max() > 1:
        raise ValueError("Floating-point pixels must be finite and in [0, 1]")
    return gray.astype(np.float64, copy=False)


def correlate2d(image, kernel):
    """커널을 뒤집지 않는 교차상관. 반사 패딩, stride 1, 출력 크기 (H, W)."""
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if image.ndim != 2 or kernel.ndim != 2:
        raise ValueError("Image and kernel must be 2-D")
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("Kernel dimensions must be odd")
    padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")

    # (H, W, kh, kw) 뷰를 만들고, 각 창과 커널의 원소별 곱을 합한다.
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum("ijmn,mn->ij", windows, kernel)


def gaussian_kernel(size, sigma):
    """중심이 (0, 0)이고 가중치 합이 1인 이산 가우시안 커널."""
    if size < 1 or size % 2 == 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Use a positive odd size and a positive finite sigma")
    radius = size // 2
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    weights = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return weights / weights.sum()


def gaussian_blur(image, size, sigma):
    # 가우시안 커널은 대칭이므로 교차상관과 합성곱의 결과가 같다.
    return correlate2d(image, gaussian_kernel(size, sigma))


def compute_gradients(image):
    """Lecture 6 p.54. x는 오른쪽, y는 아래쪽을 향한다."""
    sobel_x = np.array([[-1, 0, 1],
                        [-2, 0, 2],
                        [-1, 0, 1]], dtype=np.float64)
    return correlate2d(image, sobel_x), correlate2d(image, sobel_x.T)
