# 입력 데이터

기본 파이프라인과 E1a~E9는 이 폴더에 포함된 JPG와 수동 판정 자료만으로 실행된다. 사진은 iPhone 12 mini로 3840 × 2160, 30 fps에서 촬영한 영상에서 긴 변 1280 px, 목표 중첩률 0.6으로 추출했다.

| 입력 | 원본 영상의 프레임 번호 | 추출 기록 |
| --- | --- | --- |
| [Set 1 · 제자리 회전](frames/set1/) | 4, 128, 252, 314 | [summary.json](frames/set1/summary.json) · [manifest.csv](frames/set1/manifest.csv) |
| [Set 2 · 수평 이동](frames/set2/) | 0, 89, 189, 294, 396, 503, 599 | [summary.json](frames/set2/summary.json) · [manifest.csv](frames/set2/manifest.csv) |

파일명 `frame_001.jpg`의 번호는 추출 순서다. 원본 번호는 각 summary의 `saved[].src_frame`에서 확인한다. Set 1의 회전각 71.3°는 수평 화각 70°를 가정한 추정치다. Set 2의 실제 이동 거리와 물체까지의 거리는 추출 스크립트로 검증할 수 없다.

## 수동 평가 자료

- **E1a** — [판정 300건](annotations/e1a/labels.json)의 `sample_id`를 입력 JPG의 SHA-256, 설정, 표본 좌표와 순서로 재계산해 대조한다. 다른 표본에 기존 판정을 적용하지 않는다. [표본 좌표](../results/experiments/E1a/adjacent/sample.csv)는 판정 순번을 기준으로 연결한다. 실행 후 `results/experiments/E1a/adjacent/review.html`에서 사진을 대조할 수 있다. 판정 파일이 없으면 검토 화면을 생성하고 집계를 중단한다.
- **E3** — [set1.json](checkpoints/set1.json)에 인접한 세 쌍의 점을 쌍마다 5개씩 기록했다.
- **E7** — [e7.json](checkpoints/e7.json)에 원본 60번과 300번의 공통 지점 5쌍을 기록했다. E3와 E7은 모두 변환을 추정한 뒤에만 점을 사용한다. [검증점 입력 도구](checkpoints/README.md)

## 동영상에서 다시 추출하기

두 영상은 촬영분에서 실험에 사용한 구간을 선택한 파일이다. Google Drive에서 다운로드한 뒤 아래 경로에 저장한다. `raw/set1`, `raw/set2` 폴더가 없으면 먼저 만든다.

| 다운로드 | 저장 경로 | 분량 |
| --- | --- | --- |
| [Set 1](https://drive.google.com/file/d/1_dDhBcHcCS1i0ihGMfIWiOqT4I6Y5dL0/view?usp=sharing) | `data/raw/set1/set1.mp4` | 315프레임, 10.5초 |
| [Set 2](https://drive.google.com/file/d/1Uo7DDh8zessiHB939Ue_xWMnH7GGCGWc/view?usp=sharing) | `data/raw/set2/set2.mp4` | 600프레임, 20초 |

로컬 입력의 SHA-256은 다음과 같다.

```text
b6f86c1e62840d9d5c1e2d45340b4e8b01942478515cf00e393f9d5f9a1779f0  set1.mp4
55db6b5facdb02ab5c2e41ac668f75587ef2dcb68ae8ea558cf45ede5eef6b6a  set2.mp4
```

기본 프레임은 [제공 스크립트 실행 안내](../provided/README.md)를 따른다. E7은 영상 시작부터 [5](frames/E7/every_5/summary.json)·[15](frames/E7/every_15/summary.json)·[30](frames/E7/every_30/summary.json)·[60](frames/E7/every_60/summary.json)프레임 간격으로 각각 63·21·11·6장을 추출했다. 실험에서는 60~300 구간만 사용한다. 간격별 폴더 전체가 빠진 경우 E7은 로컬 Set 1 영상에서 해당 간격을 다시 추출한다.

기본 자료를 덮어쓰지 않고 확인할 때는 저장소 루트에서 다음과 같이 실행한다. 지정한 출력 폴더의 기존 프레임은 교체된다.

```sh
python provided/extract_frames.py data/raw/set1/set1.mp4 --set 1 --every 5 -o data/recheck/every_5
python provided/extract_frames.py data/raw/set1/set1.mp4 --set 1 --every 15 -o data/recheck/every_15
python provided/extract_frames.py data/raw/set1/set1.mp4 --set 1 --every 30 -o data/recheck/every_30
python provided/extract_frames.py data/raw/set1/set1.mp4 --set 1 --every 60 -o data/recheck/every_60
```
