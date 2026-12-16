# 파노라마 알고리즘

[main.py](../main.py)가 입력과 명령행 옵션을 읽고 [pipeline.py](pipeline.py)의 `run_pipeline`을 검출기별로 호출한다. [outputs.py](outputs.py)는 단계별 통계와 사진을 저장한다. [시각화 코드](../visualization/README.md)는 같은 결과로 설명 그림을 그린다.

| 순서 | 단계 | 호출 함수 |
| --- | --- | --- |
| 1 | 검출 | `detect_harris` 또는 `detect_sift` |
| 2 | 기술 | Harris는 `describe_sift`, SIFT는 `describe_at_scales`에서 해당 Gaussian 층에 `describe_sift` 적용 |
| 3 | 매칭 | `match_pair`에서 `match_descriptors` 호출 |
| 4 | 호모그래피 | `estimate_pair`에서 `ransac_homography` 호출 |
| 5 | 좌표계 연결 | `chain_homographies`로 기준 좌표를 정하고 `compute_canvas`로 평행이동 |
| 6 | 워핑 | `warp_image` |
| 7 | 블렌딩 | `blend_images` |

`extract_features`는 프레임별로 검출 후 필요할 때만 기술자를 만든다. 다음 사진으로 넘어가기 전에 현재 사진의 피라미드를 해제할 수 있다. `--until detection`은 기술자 계산 전에 멈춘다.

| 모듈 | 입력과 출력 |
| --- | --- |
| [image_utils.py](image_utils.py) | 흑백 영상의 명암 스케일을 맞추고, 가우시안 평활화 및 Sobel 미분을 계산한다. |
| [harris.py](harris.py) | `detect_harris`가 응답 임계값과 NMS를 통과한 좌표와 응답값을 반환한다. |
| [sift_detector.py](sift_detector.py) | 가우시안 피라미드와 DoG 극값으로 위치와 스케일을 정한다. `detect_and_describe_sift`는 해당 스케일에서 기술자를 계산한다. |
| [sift_descriptor.py](sift_descriptor.py) | 36방향 히스토그램의 주방향에 맞춰 16×16 표본을 읽고, 4×4 셀마다 8방향으로 누적해 L2 정규화한 128차원 벡터를 만든다. |
| [matching.py](matching.py) | `match_descriptors`가 첫 영상에서 둘째 영상으로 최근접 후보를 찾는다. `ratio=None`이면 거리 비율 검사를 끈다. |
| [homography.py](homography.py) | DLT로 3×3 행렬을 계산하고 좌표 투영과 재투영 오차를 구한다. |
| [ransac.py](ransac.py) | 4쌍씩 표본을 추출하고 인라이어로 재추정한다. `normalize`와 `refit`은 독립적으로 설정할 수 있다. |
| [chaining.py](chaining.py) | 인접 변환을 연결해 각 프레임을 기준 좌표로 보낸다. 캔버스에 맞춰 평행이동한 행렬도 계산한다. |
| [warping.py](warping.py) | `warp_image`가 변환한 영상과 유효 픽셀을 표시하는 불리언 마스크를 반환한다. |
| [blending.py](blending.py) | 유효 영역이 겹치는 행마다 α를 계산해 순서대로 혼합한다. `band_width=None`은 전체 폭, `0`은 중앙에서 즉시 전환한다. |

## 배열을 연결할 때

- 특징점은 `(x, y)`, 배열 접근은 `image[y, x]`로 쓴다. 좌상단 픽셀 중심이 (0, 0)이다.
- 매칭 결과의 `(i, j)`는 기술자를 계산할 수 있었던 좌표 배열의 행 번호다. 경계 등에서 제외된 점이 있어 전체 검출점의 행 번호와 다를 수 있다.
- `H`는 첫 프레임에서 다음 프레임으로 매핑한다. 기본 파이프라인은 홀수 장이면 가운데, 짝수 장이면 가운데 두 장 중 앞쪽인 `(N - 1) // 2`를 선택해 전달한다. `chain_homographies`를 직접 호출하며 기준을 생략하면 이 함수 자체는 `N // 2`를 사용한다.
- 워핑 결과의 검은색도 유효한 사진 픽셀일 수 있다. 혼합에는 `valid_mask`를 사용한다.

## 구현 참고 자료

강의 6의 특징점과 기술자, 강의 7의 파노라마 절차를 바탕으로 했다. SIFT의 스케일 간격은 D. G. Lowe (2004), *Distinctive Image Features from Scale-Invariant Keypoints* 3절의 구성을 참고했다. 좌표 정규화는 Hartley와 Zisserman의 *Multiple View Geometry in Computer Vision* 2판 4.4절을 참고했다.

E1b의 `Settings(gaussian_weighting=True)`는 대표 방향을 정한 후 기술자의 셀별 기울기 투표에만 가중치를 적용한다. 기본 설정은 False이며 [Lowe (2004), §6.1](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf#page=15)을 참고했다.

V2는 `Settings(gaussian_weighting=True, trilinear=True)`로 4×4×8 히스토그램에 공간과 방향을 함께 보간한다. [Lowe (2004), §6.1](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf#page=15)을 참고했다. 두 옵션은 독립적으로 끌 수 있으며 기본 파이프라인에서는 모두 꺼져 있다.

V3은 V2의 설정에 `clipping=True`를 추가한다. [Lowe (2004), §6.1](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf#page=16)을 따라 단위 벡터의 성분별 상한 0.2를 적용한 뒤 L2 정규화를 한 번 더 수행한다. 기본 파이프라인에서는 꺼져 있다.
