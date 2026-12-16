# 낙산 성곽 파노라마

서울 한양도성 낙산 구간에서 촬영한 두 영상으로 카메라 움직임에 따른 파노라마 정합 차이를 비교한다. 특징점 검출부터 호모그래피 추정, 워핑, 블렌딩까지 NumPy로 구현했다. 실험 10개는 입력 프레임과 수동 검증 자료를 포함하므로 영상을 내려받지 않아도 실행할 수 있다.

[빠른 시작](#빠른-시작) · [실험 재현](#실험-재현) · [알고리즘](src/README.md) · [단계별 그림](results/pipeline/README.md) · [입력 데이터](data/README.md)

## 대표 결과

![Set 1의 프레임 4장을 SIFT로 정합한 낙산 성곽 파노라마](results/panoramas/set1/ref_001/sift-blended.png)

**Set 1 · 제자리 회전** — 네 장 중 001을 기준으로 합성한 결과다. 캔버스는 4563 × 1767 px이며, 마지막 프레임의 투영 면적은 원본의 3.59배다. [Harris 결과](results/panoramas/set1/ref_001/harris-blended.png)와 [기준 프레임 비교](results/experiments/E8/figures/comparison.png)도 볼 수 있다.

![Set 2에서 성곽 정면과 구멍 내부의 정합 차이](results/experiments/E9/figures/comparison.png)

**Set 2 · 수평 이동** — 가까운 성곽 정면은 이어지지만 구멍 너머의 배경은 두 곳에 나타난다. 카메라가 옆으로 이동하면서 깊이에 따라 시차가 달라지기 때문이다. [전체 파노라마](results/experiments/E9/panoramas/set2.png) · [네 쌍의 측정값](results/experiments/E9/tables/regions.csv)

## 설치

Python 3.13과 Git을 준비한다. Windows에서 CPython 3.13.17로 검증했다. 아래 명령은 저장소 최상위 폴더에서 실행한다. 시스템에 따라 가상환경을 만들 때만 `python` 대신 `python3.13` 또는 `py -3.13`을 사용한다.

```sh
python -m venv .venv
```

가상환경을 활성화한다. PowerShell에서는 `.\.venv\Scripts\Activate.ps1`, macOS와 Linux의 bash 또는 zsh에서는 `. .venv/bin/activate`를 실행한다. 활성화가 제한된 환경에서는 아래의 `python` 자리에 Windows는 `.\.venv\Scripts\python.exe`, macOS와 Linux는 `.venv/bin/python`을 직접 지정해도 된다.

```sh
python -m pip install -r requirements.txt
```

## 빠른 시작

```sh
python main.py --detector sift
```

Set 1을 처리하고 터미널의 `Output` 경로에 결과를 저장한다. 해당 폴더에서 `sift/07_blending/panorama.png`를 열면 위의 첫 번째 파노라마를 확인할 수 있다. 각 실행은 `results/runs/` 아래 별도 폴더에 저장된다.

두 검출기의 중간 결과를 모두 보려면 다음 명령을 실행한다.

```sh
python main.py --set 1 --visualize
```

[단계별 출력 안내](visualization/README.md)에서 매칭 그림, RANSAC 뷰어와 통계 파일 위치를 확인할 수 있다.

## 실험 재현

각 행은 독립된 실행 명령이다. `--experiment` 하나로 입력 로드부터 통계와 그림 저장까지 수행한다. 실험 조건은 고정되어 있어 일반 실행 옵션과 함께 사용할 수 없다. 결과는 `results/experiments/<번호>/`의 해당 파일을 갱신한다. 기존 결과와 비교할 때는 실행 전 사본을 보관한다.

| 번호 | 비교 내용 | 실행 명령 | 보고서 자료 |
| --- | --- | --- | --- |
| E1a | Harris와 SIFT 검출기 | `python main.py --experiment E1a` | [표 1](results/experiments/E1a/summary.csv) · [그림 1](results/experiments/E1a/downscaled/positions_report.png) |
| E1b | SIFT 기술자 개선과 개별 제거 | `python main.py --experiment E1b` | [표 2](results/experiments/E1b/summary.csv) · [그림 2](results/experiments/E1b/ablation/frame_comparison.png) |
| E2 | Lowe 비율 검사 | `python main.py --experiment E2` | [표 3](results/experiments/E2/tables/summary.csv) · [그림 3](results/experiments/E2/figures/matches_000_001.png) |
| E3 | 좌표 정규화와 인라이어 재추정 | `python main.py --experiment E3` | [표 4](results/experiments/E3/tables/summary.csv) · [그림 4](results/experiments/E3/figures/reprojection.png) |
| E4 | RANSAC 반복 횟수와 허용 오차 | `python main.py --experiment E4` | [표 5](results/experiments/E4/tables/summary.csv) · [그림 5](results/experiments/E4/figures/runs.png) |
| E5 | 워핑 방향과 보간법 | `python main.py --experiment E5` | [표 6](results/experiments/E5/tables/summary.csv) · [그림 6](results/experiments/E5/figures/comparison.png) |
| E6 | 혼합 폭과 이중상 | `python main.py --experiment E6` | [표 7](results/experiments/E6/tables/summary.csv) · [그림 7](results/experiments/E6/figures/comparison.png) |
| E7 | 프레임 간격과 누적 오차 | `python main.py --experiment E7` | [표 8](results/experiments/E7/tables/summary.csv) · [그림 8](results/experiments/E7/figures/comparison.png) |
| E8 | 기준 프레임과 면적 확대 | `python main.py --experiment E8` | [표 9](results/experiments/E8/tables/summary.csv) · [그림 9](results/experiments/E8/figures/comparison.png) |
| E9 | Set 2의 시차와 정합 실패 | `python main.py --experiment E9` | [표 10](results/experiments/E9/tables/regions.csv) · [그림 10](results/experiments/E9/figures/comparison.png) |

[실험별 설정과 평가 기준](experiments/README.md)에서 통계의 단위, 수동 판정 방식, 원본 프레임 번호를 확인할 수 있다. E1a의 인접 매칭은 300개 표본을 사람이 판정했다. E3와 E7은 직접 지정한 검증점으로 평가한다. 이 자료는 모두 [data](data/README.md)에 있다.

## 파이프라인

[main.py](main.py)가 입력과 명령행 옵션을 처리하고 [src/pipeline.py](src/pipeline.py)가 검출 → 기술 → 매칭 → RANSAC과 DLT → 좌표계 연결 → 워핑 → 블렌딩을 수행한다. 각 실험은 필요한 단계만 호출한다.

| 기본 설정 | 값 |
| --- | --- |
| 검출 | Harris 최대 응답의 5%, 5×5 NMS 또는 SIFT 3옥타브, 옥타브당 3구간, 초기 σ 1.6, 대비 임계값 0.025 |
| 기술과 매칭 | 기본 SIFT 기술자 V0, 128차원, 최근접 거리 비율 < 0.75 |
| 호모그래피 | 시드 42, 500회, 재투영 오차 < 3 px, 좌표 정규화 및 인라이어 재추정 |
| 합성 | 가운데 프레임 중 왼쪽 기준, 역방향 워핑, 양선형 보간, 각 행의 전체 중첩 폭에서 선형 혼합 |

E1b에서 비교한 기술자 개선과 E6에서 비교한 50 px 혼합 폭은 기본 설정에 포함하지 않았다.

### 실행 옵션

`python main.py`는 Set 1에서 Harris와 SIFT를 각각 끝까지 실행한다. `python main.py --help`로 선택 가능한 값을 확인한다.

| 옵션 | 의미 |
| --- | --- |
| `--set` | 입력 세트 1 또는 2 |
| `--detector` | `harris`, `sift`, `both` 중 선택. 기본값은 `both` |
| `--reference` | 추출된 사진의 0부터 시작하는 순번. 기본값은 Set 1에서 1, Set 2에서 3 |
| `--until` | `detection`, `description`, `matching`, `ransac`, `chaining`, `warping`, `blending` 중 마지막 단계 지정 |
| `--visualize` | 계산한 단계의 설명 그림을 추가로 저장 |

예를 들어 `python main.py --until ransac --visualize`는 기하 검증까지 실행한다. 기준 프레임은 `chaining`부터 지정할 수 있다. 투영 범위가 무한하면 기본 실행은 합성을 중단하며 E8은 그 조건을 따로 기록한다.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [src](src/README.md) | 단계별 알고리즘과 공통 설정 |
| [experiments](experiments/README.md) | 실험별 비교 조건과 측정 코드 |
| [visualization](visualization/README.md) | 그래프, 사진 비교, 수동 검증 도구 |
| [provided](provided/README.md) | 수업 제공 프레임 추출 및 변환 쌍 평가 코드 |
| [data](data/README.md) | JPG, 추출 기록, 수동 판정과 검증점, 영상 다운로드 안내 |
| [results](results/) | [파이프라인 예시](results/pipeline/README.md), [파노라마](results/panoramas/set1/ref_001/), [실험 결과](results/experiments/) |
| [tests](tests/) | `python -m unittest discover -s tests`로 실행하는 테스트 |

영상에서 다시 추출하려면 [데이터 안내](data/README.md)를 참고한다. 촬영 영상은 Google Drive에서 제공한다. 알고리즘별 참고문헌과 구현 범위는 [구현 설명](src/README.md)에 정리했다.
