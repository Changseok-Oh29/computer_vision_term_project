import numpy as np
from matplotlib.figure import Figure
from matplotlib import patheffects


def spread(xy, indices, limit):
    """그림용 예시만 균일하게 분산한다. 통계와 추정에는 전부 사용한다."""
    if not len(indices):
        return []
    pts = xy[indices].astype(float)
    index = np.argmin(np.linalg.norm(pts - np.median(pts, axis=0), axis=1))
    nearest = np.full(len(pts), np.inf)
    selected = []
    for _ in range(min(limit, len(pts))):
        selected.append(int(indices[index]))
        nearest = np.minimum(nearest, np.linalg.norm(pts - pts[index], axis=1))
        nearest[index] = -1
        index = np.argmax(nearest)
    return selected


def inspect_pair(info, values, pair, shape):
    p, q, pred = pair.src, pair.dst, pair.predicted
    keep, err = pair.inliers, pair.errors
    h, w = shape
    # 확대 예시에서 오차가 큰 점은 H의 예측 위치까지 화면 안에 있는 경우를 우선한다.
    on_image = ((pred >= [52, 52]) & (pred < [w-52, h-52]) & (q >= 52) & (q < [w-52, h-52]) & (p >= 52) & (p < [w-52, h-52])).all(axis=1)
    good, bad = np.flatnonzero(keep), np.flatnonzero(~keep)
    good = good[np.argsort(err[good])]
    bad = bad[np.argsort(-err[bad])]
    visible_bad = bad[on_image[bad]]
    interior = good[on_image[good]]
    if len(interior):
        nearest = np.argmin(abs(err[interior] - np.median(err[good])))
        example = int(interior[nearest])
    else:
        example = int(good[len(good)//2]) if len(good) else None
    info.update(matches=values.round(7).tolist(), sample=spread(p, good, 12) + spread(p, bad, 5),
                example_in=example,
                example_out=int(visible_bad[0] if len(visible_bad) else bad[0]) if len(bad) else None)
    return info


BG, INK, MUTED = "#f5f7f8", "#132e40", "#425969"
OK, OUT, GOLD = "#36ffcf", "#ff655c", "#ffe96c"
EDGE = [patheffects.withStroke(linewidth=2.6, foreground="#0b1925")]


def header(fig, k, set_id, title, subtitle):
    fig.text(.035, .952, title, fontsize=22, fontweight="bold", color=INK)
    fig.text(.965, .953, f"SET {set_id}     /     {k:03} → {k+1:03}", fontsize=14, ha="right", color=MUTED)
    fig.text(.035, .910, subtitle, fontsize=12, color=MUTED)


def overview(k, images, pair, folder, set_id):
    fig = Figure(figsize=(14, 10.5), facecolor=BG)
    header(fig, k, set_id, "낙산 성곽   /   RANSAC 판정 결과",
           "청록 실선  ○  인라이어     ·     빨간 점선  ×  아웃라이어     |     선은 위치별 표본 최대 12 + 5개, 수치는 전체 매칭 기준")
    combined = np.concatenate(images, axis=1)
    w = images[0].shape[1]
    for r, name in enumerate(pair):
        item = pair[name]
        s = item["row"]
        y = .475 - r*.425 if len(pair) == 2 else .26
        fig.text(.035, y+.364, name, fontsize=17, color=INK, weight="bold")
        fig.text(.15, y+.365, f"후보 {s['matches']}    →    인라이어 {s['inliers']}  ({s['inlier_ratio']:.1%})"
                 f"      /      제외 {s['outliers']}", fontsize=14, color=INK)
        fig.text(.965, y+.365, f"인라이어 평균 오차   {s['mean_inlier_px'] if s['mean_inlier_px'] is not None else float('nan'):.2f} px",
                 fontsize=12, color=MUTED, ha="right")
        ax = fig.add_axes([.035, y, .93, .349])
        ax.imshow(combined, interpolation="antialiased")
        ax.axvline(w-.5, color=BG, lw=2)
        for idx in item["sample"]:
            m = item["matches"][idx]
            x, yy, u, v = m[3:7]
            ok = m[-1]
            color = OK if ok else OUT
            ax.plot([x, u+w], [yy, v], "-" if ok else "--", color=color,
                    lw=1.45, marker="o" if ok else "x", ms=5.5 if ok else 8,
                    mew=1.8, mfc=INK, path_effects=EDGE)
        ax.set_axis_off()
    fig.text(.035, .015, "SIFT 기술자   ·   거리 비율 < 0.75   ·   RANSAC 500회   ·   정규화 및 재추정   ·   최종 재투영 오차 < 3 px",
             fontsize=11, color=MUTED)
    fig.savefig(folder / f"pair_{k:03}_{k+1:03}.png", dpi=130)


def examples(k, images, pair, folder, set_id):
    fig = Figure(figsize=(14, 8.8), facecolor=BG)
    header(fig, k, set_id, "같은 지점이 맞을까?", "왼쪽 두 칸은 기술자로 연결한 두 지점, 마지막 칸은 H가 예측한 두 번째 사진의 위치다. 원의 중심을 비교한다.")
    for c, name in enumerate(pair):
        item = pair[name]
        left = .035 + c*.486 if len(pair) == 2 else .28
        fig.text(left, .842, name, color=INK, fontsize=18, weight="bold")
        for j, label in enumerate(["출발점", "매칭된 도착점", "H 예측 위치"]):
            fig.text(left + j*.149, .796, label, color=MUTED, fontsize=12)
        for r, key in enumerate(["example_in", "example_out"]):
            if item[key] is None:
                continue
            m = item["matches"][item[key]]
            bottom = .542 - r*.356
            color = OK if r == 0 else OUT
            for j, (img, (x, y)) in enumerate(zip([*images, images[1]], [m[3:5], m[5:7], m[11:13]])):
                ax = fig.add_axes([left+j*.149, bottom, .142, .226], facecolor=INK)
                ax.imshow(img, interpolation="nearest")
                ax.set(xlim=(x-50.5, x+50.5), ylim=(y+50.5, y-50.5))
                ax.plot(x, y, marker="o", ms=17, mew=1.8, mfc="none",
                        mec=GOLD if j == 2 else color, path_effects=EDGE)
                ax.set_axis_off()
            tag = "인라이어" if not r else "아웃라이어"
            fig.text(left, bottom-.046, f"{tag}   #{int(m[0])}", fontsize=13, weight="bold",
                     color="#006752" if not r else "#ab3529")
            fig.text(left+.173, bottom-.046, f"비율 {m[9]:.3f}    /    오차 {m[13]:,.2f} px",
                     fontsize=12, color=INK)
    fig.text(.035, .06, "101 × 101 px 확대    ·    인라이어는 중앙값 근처, 아웃라이어는 세 위치가 화면 안에 있는 큰 오차 사례를 표시했다.",
             color=MUTED, fontsize=11)
    fig.text(.035, .025, "판정 기준은 최종 H의 재투영 오차 3 px 미만이다. 실제 정답 여부는 별도 확인이 필요하다.",
             color=MUTED, fontsize=11)
    fig.savefig(folder / f"detail_{k:03}_{k+1:03}.png", dpi=125)
