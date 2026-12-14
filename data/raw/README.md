# 동영상 입력과 Git LFS

[Set 1](set1/README.md)과 [Set 2](set2/README.md)는 촬영 영상 중 선택한 구간이다. 두 MP4는 [저장소의 LFS 규칙](../../.gitattributes)에 따라 처리한다. JPG와 CSV는 일반 Git 파일로 둔다.

## 다운로드

[Git LFS 설치](https://git-lfs.com/) 후 Git으로 복제한 저장소의 루트에서 실행한다. ZIP을 받아 작업 중이라면 필요할 때 LFS를 설치한 뒤 Git으로 다시 복제한다.

```sh
git lfs install --local
git lfs pull
git lfs ls-files --long
```

각 영상의 SHA-256과 크기는 아래 세트별 안내에 있다. 영상 파일이 수백 바이트에 불과하고 첫 줄이 `version https://git-lfs.github.com/spec/v1`이면 포인터만 받은 상태다.

## 처음 등록할 때

Git 저장소가 초기화된 상태에서 아래 명령으로 추적 상태를 확인한다. 이미 복제된 프로젝트를 실행하기만 한다면 이 과정은 생략한다.

```sh
git lfs install --local
git add .gitattributes .gitignore
git add data/raw/set1/set1.mp4 data/raw/set2/set2.mp4
git lfs ls-files --long
```

두 경로가 모두 출력되는지 확인한다. 커밋에는 `.gitattributes`도 포함한다. [GitHub의 대용량 파일 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)와 [Git LFS 구성 방법](https://docs.github.com/en/repositories/working-with-files/managing-large-files/configuring-git-large-file-storage)을 참고한다.
