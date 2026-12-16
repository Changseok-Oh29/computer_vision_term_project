# 비교 실험

[실행 명령과 표·그림](../README.md#실험-재현) · [기본 설정](../src/pipeline.py) · [수동 평가 자료](../data/README.md)

각 실험은 저장소 루트에서 독립적으로 실행할 수 있다. 예를 들어 `python main.py --experiment E2`를 실행하면 `results/experiments/E2/`에 설정, 통계와 그림이 저장된다.

- **실험 설정**은 E1a와 E1b의 경우 각 하위 폴더의 `config.json`에, E2부터 E9까지는 각 실험 폴더의 `config.json`에 기록된다.
- **정밀도와 인라이어 비율**은 CSV에 0과 1 사이의 값으로 저장된다. 보고서의 백분율과 비교할 때는 CSV 값에 100을 곱한 뒤 표의 자릿수에 맞춰 반올림한다.
- **E6과 E8**의 비교 그림과 통계는 저장소에 포함되어 있다. 조건별 전체 해상도 PNG는 해당 실험을 실행하면 실험 폴더 아래 `panoramas/`에 생성된다.

## 특징점과 매칭

### [E1a](e1a.py) · 검출기

Harris와 SIFT에 같은 SIFT 기술자 알고리즘을 적용한다. RANSAC 전 거리 비율이 0.75 미만인 매칭을 평가한다. [요약](../results/experiments/E1a/summary.csv)의 `evaluated`는 실제 판정 수, `total_matches`는 전체 후보 수다.

- 인접 프레임은 검출기마다 3쌍에서 50개씩 비복원 추출한다. 시드 42로 표본을 섞고 검출기 이름을 숨긴 상태에서 사람이 판정했다. [쌍별 집계](../results/experiments/E1a/adjacent/summary.csv)의 표본 정밀도에 각 쌍의 전체 후보 수를 곱한 뒤 더해 정답 수를 추정했다. 300건의 표본 결과와 전체 추정치를 구분한다.
- [축소본](e1a_downscale.py)은 첫 프레임을 1.5, 2, 3배 축소해 각각 비교한다. 제공 도구가 원본 좌표를 변환한 예상 위치와 실제 매칭의 거리가 **축소본에서 2 px 미만**인 경우만 정답이다. 그림 1은 해당 매칭의 원본 위치를 표시한다.
- 개발 일지의 [Harris 25조건](../results/experiments/E1a/harris_grid.csv)과 [SIFT 대비 임계값](../results/experiments/E1a/sift_contrast.csv)도 함께 저장한다. Harris의 stone과 joint는 첫 프레임에서 좌상단 (862, 390)과 (452, 350)인 144 × 64 px 영역의 검출 수다. 이 비교로 실험 설정이 자동 변경되지는 않는다.

### [E1b](e1b.py) · SIFT 기술자

Set 1의 첫 프레임에서 축소본 세 장과 회전본 세 장(15°, 30°, 90°)을 각각 만든다. SIFT 검출기와 0.75 비율 기준을 유지하며 [7가지 구성 × 6조건](../results/experiments/E1b/summary.csv)을 평가한다.

| 구성 | 적용 기법 | 결과 폴더 |
| --- | --- | --- |
| V0 | 강의 기준 기술자 | `baseline/` |
| V1 | Gaussian weighting, σ = 8 | `gaussian/` |
| V2 | V1 + 공간 두 축과 방향에 대한 trilinear interpolation | `trilinear/` |
| V3 | V2 + 성분 상한 0.2 적용 후 재정규화 | `clipping/` |
| 제거 실험 | V3에서 한 번에 한 기법만 제거 | `ablation/without_*/` |

[제거 전후 차이](../results/experiments/E1b/ablation/comparison.csv)는 제거 후 값에서 V3 값을 뺀 것이다. `delta_pp` 단위는 %p다. Clipping을 뺀 결과는 V2와 같다. 그림 2는 3배 축소본의 (317, 196)으로 잘못 연결된 원본 점을 각 조건의 `downscale_3x.csv`에서 다시 그린다.

### [E2](e2.py) · 거리 비율

검사를 생략한 경우와 0.6, 0.75, 0.9를 비교한다. 쌍마다 RANSAC은 실제로 500회 실행한다. 표의 N₉₉는 각 쌍의 인라이어 비율 w로 계산한 이론적 필요 횟수 `ceil(log(0.01) / log(1 − w⁴))`의 평균이다. [조건별 탈락 내역](../results/experiments/E2/tables/removed_at_06.csv)에서 0.75 모델의 인라이어 중 탈락한 수와 두 모델의 최종 인라이어 수 차이를 구분할 수 있다.

## 호모그래피와 합성

| 실험 | 변경 조건과 측정 방법 | 추가 자료 |
| --- | --- | --- |
| [E3](e3.py) | A는 4점 DLT, B는 정규화만, C는 재추정만, D는 둘 다 적용한다. 독립적으로 지정한 각 쌍의 검증점 5개에서 유클리드 거리의 평균을 구한다. 비율 0.75, 인라이어 기준 3 px를 고정한다. | [점별 오차](../results/experiments/E3/tables/points.csv) |
| [E4](e4.py) | 20·100·500회와 1·3·10 px의 9개 조합을 시드 42부터 51까지 바꿔 가며 각각 10회 실행한다. 매 실행에서 세 쌍의 인라이어 수를 합산하고 10개 합계의 평균과 모분산을 구한다. | [실행별 합계](../results/experiments/E4/tables/runs.csv) |
| [E5](e5.py) | 같은 캔버스에 순방향·역방향 워핑과 최근접·양선형 보간을 조합한다. 각 프레임의 투영 영역 안에서 값이 할당되지 않은 픽셀을 센다. | [프레임별 집계](../results/experiments/E5/tables/frames.csv) |
| [E6](e6.py) | 혼합 폭은 0·10·50·200 px와 전체 중첩 폭이다. A는 0 px 경계 양쪽의 평균 절대 밝기 차이, B는 영역 내 수평·수직 이웃의 평균 절대 밝기 차이다. 이중상은 같은 위치의 사진을 비교한다. | [측정 영역](../results/experiments/E6/figures/location.png) |

## 프레임 선택과 시차

- **[E7](e7.py)** — Set 1 영상의 0번과 300번 프레임에서 공통 검증점 5쌍을 찾기 어려워 네 조건 모두 60번부터 300번까지의 구간을 사용한다. 5·15·30·60프레임 간격으로 [각 쌍](../results/experiments/E7/tables/pairs.csv)의 인라이어 수를 집계한다. 60번에서 300번까지 순서대로 합성한 변환을 [수동 검증점](../results/experiments/E7/tables/points.csv)으로 평가한다. [사전 점검](../results/experiments/E7/tables/pilot.csv) 매칭은 누적 오차 계산에서 제외한다.
- **[E8](e8.py)** — 인접 세 쌍에서 각각 추정한 행렬 세 개를 유지하고 기준만 000과 001로 바꾼다. 000 기준에서는 003의 내부에서 투영 분모가 0이 되므로 전체 크기를 정의할 수 없다. [투영 경계](../results/experiments/E8/figures/denominator.png)와 잘린 미리보기를 구분한다.
- **[E9](e9.py)** — Set 2의 일곱 장을 003 기준으로 합성한다. 첫 번째 구멍과 주변을 포함한 [네 쌍의 비교](../results/experiments/E9/figures/regions.png)에서 성곽 정면과 구멍 내부의 180 × 90 px 영역을 관찰한다. MAE는 혼합 전 공통 유효 영역의 평균 절대 밝기 차이다. 픽셀 단위의 이동 거리로 해석할 수 없다.
