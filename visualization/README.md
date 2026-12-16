# 단계별 그림 보기

저장소 루트의 [main.py](../main.py)에 `--visualize`를 붙인다. [render.py](render.py)가 파이프라인에서 계산한 배열을 받아 그림을 그린다. 각 파일을 별도 명령으로 실행하거나 기존 결과를 준비할 필요가 없다.

```sh
python main.py --set 1 --visualize
```

특정 단계에서 멈추거나 검출기를 하나만 보려면 [실행 옵션](../README.md#실행-옵션)을 참고한다. 터미널에 표시된 출력 폴더에서 아래 파일을 확인한다. 표에서 `검출기`는 `harris` 또는 `sift`다.

| 그림 위치 | 읽는 방법 |
| --- | --- |
| `검출기/01_detection/points_000.png` | 프레임별 전체 검출점이다. 한 페이지에 최대 8장을 표시한다. |
| `검출기/01_detection/frame_000_stages.png` | Harris는 미분, 응답, 임계값, NMS를 본다. SIFT는 같은 구역을 옥타브별로 확대한다. |
| `검출기/02_description/descriptor.png` | 첫 프레임의 유효 기술자 한 개를 주방향부터 정규화까지 따라간다. 유효한 예시가 있을 때만 생성한다. |
| `검출기/03_matching/neighbors.png` | 첫 쌍에서 후보가 두 개 이상이면 최근접·차근접 거리와 판정을 표시한다. |
| `검출기/03_matching/pairs_000.png` | 기하 검증 전 쌍마다 최대 30개를 표시한다. 한 페이지에 최대 3쌍을 담는다. |
| `04_ransac/pair_*.png`, `detail_*.png` | 선은 표본이고 통계는 모든 매칭을 사용한다. 확대 그림에서 매칭 위치와 최종 H의 예측 위치를 확인한다. |
| `05_chaining/canvas.png` | 왼쪽은 전체 캔버스, 오른쪽은 기준 사진 주변이다. |
| `검출기/06_warping/layers.png` | 공통 캔버스에서 사진별 위치와 유효 픽셀 수를 비교한다. |
| `검출기/07_blending/overview.png` | 첫 두 사진의 유효 영역과 α, 전체 사진의 합성 결과를 보여준다. 전체 크기 이미지는 같은 폴더의 `panorama.png`다. |

## 매칭을 직접 확인하기

```sh
python main.py --until ransac --visualize
```

`04_ransac/index.html`을 브라우저로 연다. 인접 프레임과 검출기를 선택하고 검출점, 유효 기술자, RANSAC 전후를 전환한다. 연결선을 선택하면 두 사진의 대응 위치와 H가 예측한 위치가 확대된다. 뷰어는 두 세트의 1280×720 JPG와 유한한 투영 결과를 기준으로 만든다. 사진과 매칭 데이터를 HTML에 포함하므로 별도 서버가 필요 없다.

한글 레이블이 깨질 경우 맑은 고딕, Apple SD Gothic Neo, Noto Sans CJK KR, 나눔고딕 중 사용 가능한 폰트를 확인한다. [기존 그림 모음](../results/pipeline/README.md)은 이전 구현의 예시로 보관하며 새 그림과 파일명 및 배치가 다를 수 있다.

실험별 그림은 [실험 안내](../experiments/README.md)와 [보고서 그림 목록](../README.md#실험-재현)을 참고한다.
