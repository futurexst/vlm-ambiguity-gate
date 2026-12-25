"""README 그림: 시험 영상(MOT17-02) 오탐 제거율 vs 사람 손실 곡선.

곡선 한 점 = 합격선 t 하나. p_not >= t 이면 '오탐'으로 제거한다고 볼 때
  x = 진짜 사람 중 잘못 지운 비율(사람 손실), y = 오탐 중 제거한 비율.
왼쪽 위로 붙을수록 좋은 판정기다. 곡선 아래 넓이가 AUROC.
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# (CSV, 범례 이름, 색) - 색은 이 순서로 고정
SERIES = [
    ("runs/eval/omnijev_headft_i2p1.csv",   "OmniJev + head fine-tune (final)", "#257de0"),
    ("runs/eval/omnijev_zeroshot_i2p1.csv", "OmniJev zero-shot",                "#f47230"),
    ("runs/eval/omnijev_openai_luna.csv",   "OpenAI Decisions API (P1)",        "#00b894"),
    ("runs/eval/omnijev_openai_best.csv",   "OpenAI Decisions API (verify2)",   "#f2a600"),
]
VAL = "runs/eval/omnijev_val10_headft_i2p1.csv"   # 합격선은 검증 영상에서만 계산
OPS_Q = [0.95, 0.90]         # 검증 영상 진짜 사람 p_not의 95% / 90% 분위수 (README 표와 같은 규칙)
TEXT_POS = {0.95: (0.02, 0.84), 0.90: (0.095, 0.90)}   # 설명 글자 위치 (x, y)
OUT = "docs/img/tradeoff_test02.png"
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"

# --theme dark : 다크 모드용 그림 (*_dark.png). 기본은 라이트(연회색 배경)
import sys
DARK = "--theme" in sys.argv and sys.argv[sys.argv.index("--theme") + 1] == "dark"
BG = "#161b22" if DARK else "#f6f8fa"
if DARK:
    INK, INK2, GRID = "#efefef", "#9c9c9c", "#30363d"
    _DC = {"#257de0": "#338ced", "#f47230": "#e76624", "#00b894": "#00a888", "#f2a600": "#d28e05"}
    SERIES = [(f, n, _DC[c]) for f, n, c in SERIES]
    OUT = OUT.replace(".png", "_dark.png")


def load(path):
    rows = list(csv.DictReader(open(path)))
    if not rows or "p_not" not in rows[0] or "label" not in rows[0]:
        return None
    y = np.array([r["label"] == "not_person" for r in rows], int)
    p = np.array([float(r["p_not"]) for r in rows])
    return y, p


def curve(y, p):
    ts = np.r_[np.inf, np.unique(p)[::-1]]
    x = np.array([(p[y == 0] >= t).mean() for t in ts])
    v = np.array([(p[y == 1] >= t).mean() for t in ts])
    return x, v


def auroc(y, p):
    pos, neg = p[y == 1], p[y == 0]
    gt = (pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()
    return gt / (len(pos) * len(neg))


def removal_at(x, v, loss):
    return v[x <= loss].max()


fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
print(f"{'model':<34} {'n':>4} {'AUROC':>6} {'@5%':>7} {'@10%':>7}")
for path, name, color in SERIES:
    if not os.path.exists(path):
        print(f"{name:<34} 파일 없음: {path}")
        continue
    d = load(path)
    if d is None:
        print(f"{name:<34} label/p_not 열 없음: {path}")
        continue
    y, p = d
    x, v = curve(y, p)
    a = auroc(y, p)
    print(f"{name:<34} {len(y):>4} {a:>6.3f} {removal_at(x, v, 0.05):>7.1%} {removal_at(x, v, 0.10):>7.1%}")
    ax.plot(x, v, color=color, lw=2, label=f"{name}  (AUROC {a:.3f})", zorder=3)

    if path.endswith("headft_i2p1.csv"):          # 최종 모델에만 운영점 표시
        yv, pv = load(VAL)
        for q in OPS_Q:
            t = float(np.quantile(pv[yv == 0], q))
            ox, oy = (p[y == 0] > t).mean(), (p[y == 1] > t).mean()
            print(f"  운영점 p_not > {t:.6f}: 오탐 제거 {oy:.1%}, 사람 손실 {ox:.1%}")
            ax.plot(ox, oy, "o", ms=8, color=color, mec=BG, mew=2, zorder=4)
            tx, ty = TEXT_POS[q]
            ax.annotate(f"p_not > {t:.3f}\n{oy:.1%} FP removed, {ox:.1%} people lost",
                        (ox, oy), xytext=(tx, ty), textcoords="data",
                        fontsize=8, color=INK, ha="left", va="bottom",
                        bbox=dict(fc=BG, ec="none", pad=1),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

for loss in (0.05, 0.10):
    ax.axvline(loss, color=INK2, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(loss, 1.01, f"{loss:.0%} loss", ha="center", va="bottom", fontsize=8, color=INK2,
            transform=ax.get_xaxis_transform())

ax.set_xlim(0, 0.30)
ax.set_ylim(0, 1.0)
ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Real people wrongly removed (person loss)", color=INK)
ax.set_ylabel("False positives removed", color=INK)
ax.set_title("MOT17-02 test (400 crops, conf 0.25-0.6): FP removal vs. person loss",
             fontsize=10, color=INK, loc="left", pad=16)
ax.grid(color=GRID, lw=0.8, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
fig.tight_layout()
ax.set_facecolor(BG)
fig.savefig(OUT, facecolor=BG)
print(f"\n저장: {OUT}")
