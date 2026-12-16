# Set 1 파이프라인

프레임 000~003을 사용한다. 아래 그림은 기존 구현을 점검한 예시다. 비교 실험의 예측과 결과는 별도로 관리한다.

| 단계 | 확인할 내용 | 대표 그림 |
| --- | --- | --- |
| 1. 검출 | Harris 응답과 NMS, SIFT 옥타브 | [Harris](01_detection/harris/t0.05_nms5/set1_frame_000_stages.png) · [네 장 비교](01_detection/harris/t0.05_nms5/set1_comparison.png) · [SIFT](01_detection/sift/frame_000.png) |
| 2. 기술 | 주방향과 128차원 기술자 | [패치 예시](02_description/set1_example.png) |
| 3. 매칭 | 최근접 후보의 거리 비율과 통과한 쌍 | [후보](03_matching/set1_candidates.png) · [매칭](03_matching/set1_matches.png) |
| 4. 호모그래피 | RANSAC이 분류한 인라이어와 아웃라이어 | [000–001](04_ransac/pair_000_001.png) · [확대](04_ransac/detail_000_001.png) · [통계](04_ransac/statistics/summary.csv) |
| 5. 좌표계 연결 | 001 기준의 프레임 배치 | [캔버스](05_chaining/set1_ref_001.png) |
| 6. 역방향 워핑 | 양선형 보간 후 네 장의 배치 | [Harris](06_warping/set1_ref_001/harris/overview.png) · [SIFT](06_warping/set1_ref_001/sift/overview.png) |
| 7. 블렌딩 | 유효 영역과 중첩 영역 전체의 선형 가중치 | [Harris](07_blending/set1_ref_001/harris-overview.png) · [SIFT](07_blending/set1_ref_001/sift-overview.png) |

Harris는 최대 응답의 5%와 5×5 NMS를 사용한다. SIFT의 대비 임계값은 0.025다. 매칭은 거리 비율 0.75 미만을 남긴다. RANSAC은 시드 42, 500회, 재투영 오차 3픽셀 미만을 사용하며 좌표 정규화와 인라이어 재추정을 적용한다. 인라이어는 추정된 모델과 일치하는 점으로, 독립적으로 확인한 정답과 구분한다.

[현재 버전의 그림과 저장 경로](../../visualization/README.md) · [SIFT 파노라마](../panoramas/set1/ref_001/sift-blended.png) · [Harris 파노라마](../panoramas/set1/ref_001/harris-blended.png)
