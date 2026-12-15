# 낙산 성곽 파노라마

서울 한양도성 낙산 구간에서 iPhone 12 mini로 촬영한 영상으로 파노라마를 만든다. Set 1은 제자리에서 회전하며 찍은 장면이고, Set 2는 옆으로 이동하면서 가까운 성벽과 먼 풍경을 함께 담은 장면이다.

[단계별 그림](results/pipeline/README.md) · [알고리즘](src/README.md) · [데이터](data/README.md) · [비교 실험](experiments/README.md)

![Set 1의 SIFT 검출기, 001 기준, 전체 폭 블렌딩](results/panoramas/set1/ref_001/sift-blended.png)

**Set 1 구현 예시** · 프레임 4장, 기준 001, 역방향 워핑과 양선형 보간, 겹친 영역 전체에서 선형 블렌딩. [Harris 결과](results/panoramas/set1/ref_001/harris-blended.png)도 같은 설정으로 확인할 수 있다.

## 빠른 시작

Python 3.13 가상환경을 활성화하고 저장소 최상위 폴더에서 실행한다. 처음 한 번 의존성을 설치한다.

```sh
python -m pip install -r requirements.txt
```

**Set 1의 파노라마와 모든 단계의 그림을 보려면 아래 한 줄을 실행한다.**

```sh
python main.py --set 1 --visualize
```

저장소의 JPG 네 장을 읽어 Harris와 SIFT 검출기로 각각 파노라마를 만든다. 별도로 영상을 받거나 이전 단계를 실행할 필요가 없다. 터미널 첫 줄의 `Output` 경로를 열어 아래 파일부터 확인한다.

- `harris/07_blending/panorama.png`와 `sift/07_blending/panorama.png`에 전체 크기 파노라마가 저장된다.
- `04_ransac/index.html`을 브라우저에서 열면 매칭된 점과 호모그래피로 예측한 위치를 직접 비교할 수 있다.
- `config.json`에서 실행 명령, 입력 프레임, 설정과 검출기별 완료 단계를 확인할 수 있다.

## 실행 옵션

```sh
python main.py --help
```

| 옵션 | 기본값 | 동작 |
| --- | --- | --- |
| `--set 1` 또는 `--set 2` | `1` | `data/frames/setN/summary.json`의 `saved` 순서로 JPG를 읽는다. Set 1은 4장, Set 2는 7장이다. |
| `--detector harris`, `sift`, `both` | `both` | 검출기를 고른다. 두 경로 모두 128차원 SIFT 기술자를 쓴다. `both`는 두 결과를 따로 만든다. |
| `--until 단계` | `blending` | 검출부터 지정한 단계까지 계산하고 멈춘다. |
| `--reference 번호` | `(N - 1) // 2` | `chaining`부터 사용한다. 추출된 사진의 순번을 0부터 센다. 기본값은 Set 1에서 1, Set 2에서 3이다. |
| `--visualize` | 생략 | 완료한 단계의 설명 그림을 추가로 저장한다. 옵션을 생략해도 통계와 최종 파노라마는 저장된다. |

### 원하는 단계까지만 보기

각 행은 독립된 명령이다. 여러 명령을 차례대로 실행할 필요가 없다. 아래 예시는 모두 Set 1을 사용한다. 검출기를 따로 지정하지 않으면 두 경로를 모두 실행한다.

| 마지막 단계 | 실행 명령 | 확인할 내용 |
| --- | --- | --- |
| 1. 검출 | `python main.py --until detection --visualize` | Harris 코너와 SIFT 옥타브별 위치. 기술자는 계산하지 않는다. |
| 2. 기술 | `python main.py --until description --visualize` | 주방향, 회전한 16×16 표본, 128차원 기술자 |
| 3. 매칭 | `python main.py --until matching --visualize` | 인접 사진의 최근접 후보 두 개와 비율 검사 결과 |
| 4. 호모그래피 | `python main.py --until ransac --visualize` | RANSAC 인라이어, 아웃라이어, 재투영 오차 및 HTML 뷰어 |
| 5. 좌표계 연결 | `python main.py --until chaining --reference 1 --visualize` | 기준 사진에 대한 변환과 공통 캔버스 배치 |
| 6. 워핑 | `python main.py --until warping --visualize` | 변환한 프레임별 투명 PNG와 유효 영역 |
| 7. 블렌딩 | `python main.py --visualize` | 중첩 가중치와 최종 파노라마 |

### 검출기를 하나만 선택하기

Harris로 검출하고 SIFT로 기술한 뒤 매칭까지만 확인한다.

```sh
python main.py --detector harris --until matching --visualize
```

SIFT 검출기로 기준 프레임 001에 맞춘 파노라마와 통계만 만든다.

```sh
python main.py --detector sift --reference 1
```

Set 2의 입력과 검출만 확인하려면 다음 명령을 쓴다.

```sh
python main.py --set 2 --until detection --visualize
```

## 결과 읽기

실행할 때마다 `results/runs/set{번호}_{검출기}_{마지막단계}_{시각}/` 폴더가 생긴다. 이 폴더는 로컬 확인용으로 Git에서 제외한다. 기존 [단계별 예시](results/pipeline/README.md)와 [파노라마](results/panoramas/set1/ref_001/README.md)는 유지된다.

아래 경로는 출력 폴더의 `harris/` 또는 `sift/`를 기준으로 한다. 중간 단계에서 멈추면 그 이후의 폴더는 만들지 않는다.

| 경로 | 저장 내용 |
| --- | --- |
| `01_detection/` | `summary.csv`와 프레임별 검출 위치, 응답값 또는 스케일 |
| `02_description/` | `summary.csv`의 제외 사유와 유효 기술자 수, 프레임별 기술자 행과 검출점 행의 대응 |
| `03_matching/` | `summary.csv`와 통과한 쌍별 좌표, L2 거리 `d1`, `d2`, 비율 |
| `04_ransac/` | `summary.csv`, 쌍별 CSV의 예측 좌표·오차·인라이어 여부, JSON의 4점 표본 행렬과 최종 H |
| `05_chaining/` | `canvas.json`의 변환 행렬과 크기, `corners.csv`의 꼭짓점, `inliers.csv`의 캔버스 좌표 오차 |
| `06_warping/` | `summary.csv`의 유효 픽셀 수. 캔버스 크기의 개별 레이어 `frame_*.png`는 `--until warping`에서만 저장한다. |
| `07_blending/` | `panorama.png`, 마스크 합집합과 단일 사진 영역의 색 보존을 확인한 `checks.json` |

`--visualize`를 켜면 [설명 그림](visualization/README.md)이 추가된다. 여러 경로를 함께 표시할 수 있는 `04_ransac/` 그림과 HTML, `05_chaining/canvas.png`는 검출기 폴더와 같은 높이에 둔다.

### 기본 설정과 검증

[Settings](src/pipeline.py)에서 Harris는 최대 응답의 5%와 5×5 NMS를 사용한다. SIFT는 3개 옥타브, 옥타브당 3개 스케일 간격, 초기 σ 1.6, 대비 임계값 0.025를 사용한다. 매칭은 `d1/d2 < 0.75`를 적용한다. RANSAC은 시드 42로 500회 반복하며 좌표 정규화와 인라이어 재추정을 사용한다. 최종 H의 재투영 오차가 3픽셀 미만인 쌍을 인라이어로 센다. 역방향 워핑과 양선형 보간을 적용하고, 유효 마스크가 겹치는 행마다 전체 중첩 폭에 걸쳐 선형 혼합한다. `band_width=null`은 전체 폭을 의미한다.

Set 1 기본 실행을 [기존 통계](results/pipeline/04_ransac/statistics/summary.csv)와 대조할 때 아래 수치를 참고한다. 쌍별 표기는 인라이어 수 / 비율 검사 통과 수다. 인라이어는 추정한 H와의 일치 여부를 나타낸다. 올바른 매칭 수를 평가하려면 별도의 검증이 필요하다.

| 검출기 | 000 → 001 | 001 → 002 | 002 → 003 | 캔버스 크기 |
| --- | --- | --- | --- | --- |
| Harris | 157 / 194 | 148 / 186 | 528 / 568 | 4609 × 1780 |
| SIFT | 278 / 358 | 292 / 352 | 527 / 588 | 4563 × 1767 |

명령 인자나 입력 오류는 종료 코드 2로 알린다. 매칭 부족, 무한선을 지나는 투영, 워핑 메모리 추정치 3 GiB 초과 등으로 계산을 중단하면 종료 코드 1을 반환한다. `config.json`에서 검출기별 `completed`와 `failure`를 확인한다. 성공한 앞 단계의 통계는 남는다. 메모리 한도는 과제 조건과 별개로 대형 배열 할당을 막기 위한 구현상의 기준이다.

[단위 테스트](tests/README.md)는 촬영 영상 없이 실행할 수 있다.

```sh
python -m unittest discover -s tests
```

## 비교 실험과 입력 영상

현재 명령은 과제 §2.2의 기본 파이프라인과 시각화를 실행한다. [E1a부터 E9까지의 비교 실험](experiments/README.md)은 실험 전 예측을 기록한 뒤 순서대로 추가할 예정이다. 실험별 단일 옵션과 보고서 수치 재현은 추후 각 실험의 통계 파일과 함께 검증한다.

프레임을 다시 추출하거나 E7의 프레임 간격을 비교할 때는 아래 영상을 내려받아 [지정된 경로](data/raw/README.md)에 저장한다.

**촬영 영상 다운로드** · [Set 1 · 회전 · 10.5초](https://drive.google.com/file/d/1_dDhBcHcCS1i0ihGMfIWiOqT4I6Y5dL0/view?usp=sharing) · [Set 2 · 옆으로 이동 · 20초](https://drive.google.com/file/d/1Uo7DDh8zessiHB939Ue_xWMnH7GGCGWc/view?usp=sharing)

## 저장소 안내

| 폴더 | 확인할 내용 |
| --- | --- |
| [data](data/README.md) | 영상, 추출된 프레임, 촬영·선택 기록, 수동 검증점 |
| [provided](provided/README.md) | 수업에서 제공한 프레임 추출과 매칭 평가 도구 |
| [src](src/README.md) | NumPy로 구현한 검출, 기술, 매칭, 정합과 합성 |
| [visualization](visualization/README.md) | 그림과 HTML 뷰어 사용법 |
| [experiments](experiments/README.md) | E1a~E9의 비교 조건과 구현 상태 |
| [results](results/README.md) | 구현 예시, 실험 결과, 파노라마 저장 위치 |
| [tests](tests/README.md) | 단위 테스트 범위와 실행 방법 |
