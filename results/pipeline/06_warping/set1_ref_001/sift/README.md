# SIFT 워핑

[개별 사진과 겹친 결과](overview.png)는 4563×1767 캔버스를 사용한다. `python main.py --detector sift --until warping`을 실행하면 새 실행 폴더의 sift/06_warping/에 `frame_000.png`부터 `frame_003.png`까지 생성된다. 각 PNG의 알파 채널은 유효 픽셀에 255, 나머지에 0을 기록한다. 블렌딩은 이 마스크로 가중치를 새로 계산한다.

[단계별 결과로 돌아가기](../../../README.md)
