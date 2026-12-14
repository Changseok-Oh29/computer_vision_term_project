# 수업 제공 도구

[extract_frames.py](extract_frames.py)는 촬영 영상을 분석하고 프레임을 추출한다. [test_pairs.py](test_pairs.py)는 알려진 변환으로 사진 쌍을 만들어 매칭을 평가한다. 두 파일은 제공된 버전을 유지했다.

## 영상 다시 추출하기

[영상 두 개](../data/raw/README.md)를 받은 뒤 저장소 루트에서 실행한다. 아래의 `python`은 Windows에서는 `.\.venv\Scripts\python.exe`, macOS·Linux에서는 `.venv/bin/python`을 가리킨다.

```text
python provided/extract_frames.py data/raw/set1/set1.mp4 --set 1 -o data/recheck/set1
python provided/extract_frames.py data/raw/set2/set2.mp4 --set 2 -o data/recheck/set2
```

스크립트가 출력 폴더의 기존 `frame_*.jpg`와 `frame_*.png`를 지우므로 재확인용 경로를 지정했다. `--every N`은 영상의 N프레임 간격으로 선택한다. 간격을 바꾸면 출력 경로도 나눈다.

## 변환을 아는 이미지 쌍

`downscaled_copy`와 `rotated_copy`가 복사본과 원본에서 복사본으로 가는 변환 T를 반환한다. `correct_matches`는 복사본에서 오차가 기본 2픽셀 미만인 매칭을 참으로 표시한다. 직접 실행할 때의 OpenCV 검출기는 제공 파일의 자체 점검용이다. 비교 실험에는 [직접 구현한 함수](../src/README.md)를 사용한다.
