"""과제 §2.2. 검출기 한 종류의 결과를 메모리에서 연결한다. 파일 입출력과 그림은 호출자가 담당한다."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .harris import detect_harris
from .sift_detector import detect_sift, describe_at_scales
from .sift_descriptor import describe_sift, sample_window
from .matching import match_descriptors
from .ransac import ransac_homography
from .homography import project_points, reprojection_error
from .chaining import CanvasGeometry, chain_homographies, compute_canvas
from .warping import warp_image
from .blending import blend_images

STEPS = ("detection", "description", "matching", "ransac", "chaining", "warping", "blending")
DETECTORS = ("harris", "sift")


@dataclass(frozen=True)
class Settings:
    threshold_ratio: float = 0.05
    nms_size: int = 5
    contrast_threshold: float = 0.025
    octaves: int = 3
    scales: int = 3
    sigma0: float = 1.6
    ratio: float | None = 0.75
    iterations: int = 500
    threshold: float = 3.0
    normalize: bool = True
    refit: bool = True
    seed: int = 42
    direction: str = "inverse"
    interpolation: str = "bilinear"
    band_width: int | None = None
    gaussian_weighting: bool = False
    trilinear: bool = False
    clipping: bool = False


@dataclass
class Features:
    raw: np.ndarray
    detection: dict
    xy: np.ndarray | None = None
    descriptors: np.ndarray | None = None
    indices: np.ndarray | None = None
    skipped: dict = field(default_factory=dict)
    example: dict | None = None


@dataclass
class Pair:
    matches: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    neighbors: dict
    H: np.ndarray | None = None
    inliers: np.ndarray | None = None
    models: dict = field(default_factory=dict)
    predicted: np.ndarray | None = None
    errors: np.ndarray | None = None


@dataclass
class Result:
    detector: str
    reference: int
    settings: Settings
    features: list[Features] = field(default_factory=list)
    pairs: list[Pair] = field(default_factory=list)
    to_reference: np.ndarray | None = None
    canvas: CanvasGeometry | None = None
    warped: list[np.ndarray] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)
    panorama: np.ndarray | None = None
    valid: np.ndarray | None = None
    completed: str | None = None
    failure: str | None = None

    @property
    def name(self):
        return "Harris" if self.detector == "harris" else "SIFT"


def _example(feature, detail, factor, spacing, count):
    # 실제로 사용한 층에서 그림에 필요한 한 점의 16×16 표본만 보관한다.
    j = int(np.argmin(np.sum((feature.xy[:count] - [1085, 367])**2, axis=1)))
    angle = detail["angles_rad"][j]
    patch = sample_window(detail["ix"], detail["iy"], feature.xy[j] / factor, angle, spacing)
    return dict(xy=feature.xy[j], angle=angle, spacing=spacing*factor, patch=patch,
                hist36=detail["hist36"][j], cells=detail["cells"][j], vector=feature.descriptors[j])


def extract_features(gray, detector, settings=Settings(), *, describe=True, example=False):
    """한 장씩 처리한다. 전체 검출점과 유효 기술자의 행 번호를 구분한다."""
    st = {}
    if detector == "harris":
        raw, scores = detect_harris(gray, threshold_ratio=settings.threshold_ratio,
                                    nms_size=settings.nms_size, stages=st)
        info = dict(scores=scores, params=st["params"], peak=float(st["response"].max()),
                    threshold=float(st["threshold"]), candidates_n=int(np.count_nonzero(st["candidates"])))
        if example:
            info.update({k: st[k] for k in ("gray", "ix", "iy", "response", "candidates", "keep")})
    elif detector == "sift":
        raw, _ = detect_sift(gray, octaves=settings.octaves, scales=settings.scales,
                             sigma0=settings.sigma0, contrast_threshold=settings.contrast_threshold,
                             stages=st)
        info = {k: st[k] for k in ("xy", "sigma", "octave", "level", "response")}
    else:
        raise ValueError(f"Unknown detector: {detector}")

    f = Features(raw, info)
    if not describe:
        return f
    if detector == "harris":
        st = {}
        f.xy, f.descriptors = describe_sift(
            gray, raw, stages=st, gaussian_weighting=settings.gaussian_weighting,
            trilinear=settings.trilinear, clipping=settings.clipping)
        if example and len(f.xy):
            f.example = _example(f, st, 1, 1., len(f.xy))
    else:
        f.xy, f.descriptors = describe_at_scales(
            st, example=example, gaussian_weighting=settings.gaussian_weighting,
            trilinear=settings.trilinear, clipping=settings.clipping)
        if "example" in st:
            f.example = _example(f, *st["example"])
    f.indices, f.skipped = st["indices"], st["skipped"]
    return f


def match_pair(a, b, ratio=0.75):
    neighbors = {}
    matches = match_descriptors(a.descriptors, b.descriptors, ratio, stages=neighbors)
    i, j = matches.T
    return Pair(matches, a.xy[i], b.xy[j], neighbors)


def estimate_pair(pair, settings=Settings()):
    """매칭을 재사용한다. 인라이어 재분류와 오차 계산은 최종 H 기준이다."""
    if len(pair.matches) < 4:
        raise ValueError(f"need 4 matches, found {len(pair.matches)}")
    H, mask = ransac_homography(pair.src, pair.dst, iterations=settings.iterations,
                                threshold=settings.threshold, normalize=settings.normalize,
                                refit=settings.refit, seed=settings.seed, stages=pair.models)
    pair.H, pair.inliers = H, mask
    pair.predicted = project_points(pair.src, H)
    pair.errors = reprojection_error(pair.src, pair.dst, H)
    return H


def run_pipeline(images, detector, *, until="blending", reference_index=None,
                 settings=Settings(), visualize=False, progress=None):
    """BGR 사진 목록 → 한 검출기의 단계별 결과. 실패한 경우 직전 단계의 결과도 남긴다."""
    if until not in STEPS or detector not in DETECTORS:
        raise ValueError("Invalid pipeline stage or detector")
    n = len(images)
    ref = (n - 1) // 2 if reference_index is None else reference_index
    if not n or not 0 <= ref < n:
        raise ValueError("Invalid reference frame")
    if n < 2 and STEPS.index(until) >= STEPS.index("matching"):
        raise ValueError("Matching requires at least two frames")
    result = Result(detector, ref, settings)

    def stop(stage):
        result.completed = stage
        if progress:
            progress(stage, result)
        return stage == until

    # 검출과 기술을 프레임별로 묶으면 앞 프레임의 Gaussian 피라미드를 버릴 수 있다.
    for i, bgr in enumerate(images):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        result.features.append(extract_features(gray, detector, settings,
                                describe=until != "detection", example=visualize and i == 0))
    if stop("detection") or stop("description"):
        return result

    result.pairs = [match_pair(a, b, settings.ratio)
                    for a, b in zip(result.features, result.features[1:])]
    if stop("matching"):
        return result

    for k, pair in enumerate(result.pairs):
        try:
            estimate_pair(pair, settings)
        except (ValueError, np.linalg.LinAlgError) as exc:
            result.failure = f"ransac {k:03}->{k+1:03}: {exc}"
            return result
    if stop("ransac"):
        return result

    try:
        result.to_reference = chain_homographies([p.H for p in result.pairs], ref)
        result.canvas = compute_canvas([im.shape[:2] for im in images], result.to_reference)
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.failure = f"chaining (reference {ref}): {exc}"
        return result
    if stop("chaining"):
        return result

    canvas = result.canvas
    shape = canvas.height, canvas.width
    # 발산에 가까운 변환이 거대한 메모리를 요청하는 경우 원래 캔버스 수치를 남긴다.
    estimated_bytes = canvas.width * canvas.height * (4*n + 48)
    if estimated_bytes > 3 * 1024**3:
        result.failure = f"warping: {canvas.width}x{canvas.height} exceeds 3 GiB estimate. Try another reference."
        return result
    for i, (image, H) in enumerate(zip(images, canvas.homographies, strict=True)):
        layer, mask = warp_image(image, H, shape, settings.direction, settings.interpolation)
        if not mask.any():
            result.failure = f"warping: no valid pixels in frame {i:03}"
            return result
        result.warped.append(layer)
        result.masks.append(mask)
    if stop("warping"):
        return result

    result.panorama, result.valid = blend_images(result.warped, result.masks, settings.band_width)
    stop("blending")
    return result
