# Set 1 단계별 시각화

입력은 [Set 1의 네 프레임](../data/frames/set1/README.md)이다. 먼저 [설치 안내](../README.md)를 따른다. 아래 `python`은 저장소 루트에서 Windows에서는 `.\.venv\Scripts\python.exe`, macOS·Linux에서는 `.venv/bin/python`으로 바꾸면 된다.

## 검출과 매칭 과정 보기

각 명령은 JPG에서 독립적으로 실행된다. 필요로 하는 그림만 골라 만들 수 있다.

```text
python -m visualization.detection_harris
python -m visualization.detection_harris --set1
python -m visualization.detection_sift
python -m visualization.description
python -m visualization.matching
```

첫 명령은 000의 중간 단계를 보여 준다. 두 번째 명령은 동일한 설정으로 네 장을 나란히 배치한다. SIFT 검출 그림은 옥타브별로 점을 구분한다. 기술자와 매칭 그림에서는 Harris 좌표를 사용한다.

## 두 검출기로 파노라마 만들기

| 실행 순서 | 읽는 자료와 생성 결과 |
| --- | --- |
| `python -m visualization.ransac` | 네 JPG에서 두 검출기의 특징점과 매칭을 다시 구한다. 각 쌍의 H와 인라이어를 저장하고 로컬에서 열 수 있는 `index.html`도 만든다. |
| `python -m visualization.chaining --reference 1` | 위 CSV와 JSON으로 기준 001의 캔버스를 계산한다. |
| `python -m visualization.warping` | 캔버스 행렬과 네 JPG를 읽어 검출기별 워핑 레이어를 만든다. |
| `python -m visualization.blending` | 레이어의 유효 영역을 사용해 각 검출기의 파노라마와 α 그림을 저장한다. |

현재 워핑·혼합 예시는 네 장과 기준 001에 맞춰져 있다. 개별 레이어는 Git에서 제외하므로 처음에는 워핑을 거쳐야 한다. `preview_reference.py`는 기준을 바꿨을 때 무한대로 발산하는 부분을 잘라 살펴보는 보조 도구다.

[그림과 통계 찾아보기](../results/pipeline/README.md) · 한글이 깨지면 맑은 고딕, AppleGothic, Noto Sans CJK KR 중 하나가 설치되어 있는지 확인한다.
