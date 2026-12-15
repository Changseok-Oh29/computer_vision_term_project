# 단위 테스트

[가상환경](../README.md#빠른-시작)을 활성화한 뒤 저장소 루트에서 실행한다. 촬영 영상을 내려받지 않아도 검사할 수 있다.

```sh
python -m unittest discover -s tests
```

한 단계만 확인할 때는 명령 끝에 `-p "test_warping.py"`처럼 대상 파일을 붙인다. 실패한 케이스 이름과 입력 조건은 `-v`를 추가해 확인한다.

- 검출과 매칭은 [SIFT 검출](test_sift_detector.py), [기술자](test_sift_descriptor.py), [거리 비율 검사](test_matching.py)로 나누어 검사한다.
- 정합은 [호모그래피](test_homography.py), [RANSAC](test_ransac.py), [행렬 연결](test_chaining.py)을 검사한다.
- 합성은 [워핑](test_warping.py), [블렌딩](test_blending.py), [무한 경계 미리보기](test_preview_reference.py)를 검사한다.
- [파이프라인 테스트](test_pipeline.py)는 일곱 단계에서 각각 멈추는 경우, 기준 프레임 선택, 매칭 부족, 시각화와 기술자의 일치, 명령행의 출력 폴더 분리를 확인한다.

실제 촬영 데이터의 성능은 [비교 실험](../experiments/README.md)에서 평가한다.
