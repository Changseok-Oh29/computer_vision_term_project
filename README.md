# 낙산 성곽 파노라마

서울 한양도성 낙산 구간에서 iPhone 12 mini로 촬영한 영상으로 파노라마를 만든다. Set 1은 제자리에서 회전하며 찍은 장면이고, Set 2는 옆으로 이동하면서 가까운 성벽과 먼 풍경을 함께 담은 장면이다.

[단계별 그림](results/pipeline/README.md) · [알고리즘](src/README.md) · [데이터](data/README.md) · [비교 실험](experiments/README.md)

![Set 1의 SIFT 검출기, 001 기준, 전체 폭 블렌딩](results/panoramas/set1/ref_001/sift-blended.png)

**Set 1 구현 예시** · 프레임 4장, 기준 001, 역방향 워핑과 양선형 보간, 겹친 영역 전체에서 선형 블렌딩. [Harris 결과](results/panoramas/set1/ref_001/harris-blended.png)도 같은 설정으로 확인할 수 있다.

## 빠른 시작

저장소 루트에서 실행한다. 추출된 JPG 11장과 두 세트의 `summary.json`을 포함하므로 바로 아래 명령으로 Set 1 파노라마를 만들 수 있다.

**촬영 영상 다운로드** · [Set 1 · 회전 · 10.5초](https://drive.google.com/file/d/1_dDhBcHcCS1i0ihGMfIWiOqT4I6Y5dL0/view?usp=sharing) · [Set 2 · 옆으로 이동 · 20초](https://drive.google.com/file/d/1Uo7DDh8zessiHB939Ue_xWMnH7GGCGWc/view?usp=sharing)

영상에서 프레임을 다시 추출하거나 E7의 프레임 간격을 비교할 때는 [영상 저장 경로](data/raw/README.md)를 확인한다.

### 1. Python 환경 준비

Python 3.13과 [requirements.txt](requirements.txt)의 패키지 버전을 기준으로 한다. Windows에서 실행을 확인했다. macOS와 Linux 명령은 해당 운영체제의 가상환경 경로에 맞췄다.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`py`가 없고 `python --version`이 3.13이라면 첫 줄을 `python -m venv .venv`로 바꾼다. 가상환경 활성화 스크립트를 실행할 필요가 없다.

**macOS · Linux** (bash 또는 zsh)

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

`python3`가 3.13이면 첫 줄에서 `python3`를 사용해도 된다. 고정한 OpenCV 버전의 macOS 사전 빌드 패키지는 macOS 15 이상용이다. Linux에서 `venv` 생성이 되지 않으면 사용 중인 Python 버전에 맞는 venv 패키지를 설치한다.

### 2. Set 1 파노라마 재현

아래 네 명령으로 특징점 검출부터 합성까지 다시 계산한다. 두 검출기가 모두 실행되며 같은 이름의 결과는 갱신된다.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m visualization.ransac
.\.venv\Scripts\python.exe -m visualization.chaining --reference 1
.\.venv\Scripts\python.exe -m visualization.warping
.\.venv\Scripts\python.exe -m visualization.blending
```

**macOS · Linux**

```bash
.venv/bin/python -m visualization.ransac
.venv/bin/python -m visualization.chaining --reference 1
.venv/bin/python -m visualization.warping
.venv/bin/python -m visualization.blending
```

[파노라마 두 장](results/panoramas/set1/ref_001/README.md)과 [인접 프레임별 매칭 통계](results/pipeline/04_ransac/statistics/summary.csv)를 확인한다. 검출·기술·매칭 과정의 그림을 각각 다시 만들려면 [시각화 실행 순서](visualization/README.md)를 따른다.

## 저장소 안내

| 폴더 | 확인할 내용 |
| --- | --- |
| [data](data/README.md) | 영상, 추출된 프레임, 촬영·선택 기록, 수동 검증점 |
| [provided](provided/README.md) | 수업에서 제공한 프레임 추출과 매칭 평가 도구 |
| [src](src/README.md) | NumPy로 구현한 검출, 기술, 매칭, 정합과 합성 |
| [visualization](visualization/README.md) | 단계별 그림과 통계 생성 명령 |
| [experiments](experiments/README.md) | E1a~E9의 비교 조건과 구현 상태 |
| [results](results/README.md) | 구현 예시, 실험 결과, 파노라마 저장 위치 |
| [tests](tests/README.md) | 단위 테스트 범위와 실행 방법 |
