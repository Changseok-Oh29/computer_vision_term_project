# 단위 테스트

[가상환경](../README.md#설치)을 활성화한 뒤 저장소 루트에서 실행한다. 촬영 영상을 내려받지 않아도 검사할 수 있다.

```sh
python -m unittest discover -s tests
```


- 검출과 매칭은 [SIFT 검출](test_sift_detector.py), [기술자](test_sift_descriptor.py), [거리 비율 검사](test_matching.py)로 나누어 검사한다.
- 정합은 [호모그래피](test_homography.py), [RANSAC](test_ransac.py), [행렬 연결](test_chaining.py)을 검사한다.
- 정합 이후에는 [워핑](test_warping.py), [블렌딩](test_blending.py), [무한 경계 미리보기](test_preview_reference.py)를 검사한다.
- [파이프라인](test_pipeline.py)과 실험별 테스트는 합성 입력에서 중간 종료, 수동 판정 검증, 오차와 통계 계산을 확인한다.

[입력 검사](test_inputs.py)는 실험 결과와 MP4 없이 프레임 목록, 검증점과 판정 파일을 읽을 수 있는지 확인한다.

실제 프레임에서 수치를 확인하려면 [해당 실험](../README.md#실험-재현)을 실행하고 요약 CSV를 비교한다.
