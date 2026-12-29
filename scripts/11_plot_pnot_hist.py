"""README 그림: '사람 아님' 점수(p_not) 분포 - 최종 비교 대상 3개 모델.

위 줄은 진짜 사람, 아래 줄은 오탐. 점선은 그 이미지에서 사람을 약 5% 잃도록 맞춘 비교용 기준선
(05_compare.py의 removal_at과 같은 계산: 사람 p_not의 95% 분위수보다 크면 지움).
사용법: python scripts/11_plot_pnot_hist.py [--data pp22|mot17] [--theme dark]
  pp22  = 새 영상(PersonPath22) 605장, README에 쓰는 그림 (기본)
  mot17 = MOT17 시험 영상 400장
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

MODELS = [("headft_i2p1", "OmniJev", "MOT17 헤드 튜닝"),
          ("gemini_best", "Gemini", "질문 최적화"),
          ("openai_best", "OpenAI", "질문 최적화")]
DATA = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "pp22"
if DATA not in ("pp22", "mot17"):
    raise SystemExit("[중단] --data 는 pp22 또는 mot17")
PRE, OUT, YMAX = {"pp22": ("pp22_", "docs/img/pnot_hist_pp22.png", 305), "mot17": ("", "docs/img/pnot_hist_test02.png", 200)}[DATA]
DARK = "--theme" in sys.argv and sys.argv[sys.argv.index("--theme") + 1] == "dark"
if DARK:
    BG, INK, INK2, GRID, C_PERSON, C_NOT = "#161b22", "#efefef", "#9c9c9c", "#30363d", "#338ced", "#e76624"
    OUT = OUT.replace(".png", "_dark.png")
else:
    BG, INK, INK2, GRID, C_PERSON, C_NOT = "#f6f8fa", "#222222", "#666666", "#e6e6e6", "#257de0", "#f47230"

# 한글 글꼴: 설치된 것 중 앞에서부터 사용
_have = {f.name for f in font_manager.fontManager.ttflist}
_font = next((n for n in ("NanumSquare", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic") if n in _have), None)
if _font is None:
    raise SystemExit("[중단] 한글 글꼴이 없습니다. 예: sudo apt install fonts-nanum")
plt.rcParams["font.family"] = _font
plt.rcParams["axes.unicode_minus"] = False


def read(tag):
    return {x["path"]: x for x in csv.DictReader(open(f"runs/eval/omnijev_{PRE}{tag}.csv"))}


# 세 모델이 모두 채점한 이미지만 쓴다 (새 영상은 Google이 거부한 1장을 세 모델에서 똑같이 뺀다)
ROWS = {tag: read(tag) for tag, _, _ in MODELS}
PATHS = [p for p in ROWS[MODELS[0][0]] if all(p in d for d in ROWS.values())]
print(f"이미지 {len(PATHS)}장")


def load(tag):
    r = [ROWS[tag][p] for p in PATHS]
    return np.array([x["label"] == "not_person" for x in r]), np.array([float(x["p_not"]) for x in r])


def pct(v):
    return f"{100 * v:.1f}".rstrip("0").rstrip(".") + "%"


BINS = np.linspace(0, 1, 11)
fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.5), dpi=200, sharex=True, sharey=True)
for j, (tag, name, sub) in enumerate(MODELS):
    y, p = load(tag)
    thr = float(np.quantile(p[~y], 0.95))
    for i, (mask, color, who) in enumerate(((~y, C_PERSON, "사람"), (y, C_NOT, "오탐"))):
        ax = axes[i][j]
        q = p[mask]
        keep, _ = np.histogram(q[q <= thr], bins=BINS)
        cut, _ = np.histogram(q[q > thr], bins=BINS)
        x = BINS[:-1] + 0.05
        ax.bar(x, keep, width=0.088, color=color, alpha=0.32, lw=0, zorder=3)              # 옅은 색 = 남김
        ax.bar(x, cut, bottom=keep, width=0.088, color=color, lw=0, zorder=3)              # 원래 색 = 지움
        ax.axvline(thr, color=INK2, lw=1, ls=(0, (3, 2)), zorder=2)
        nk, nc = int(keep.sum()), int(cut.sum())
        assert nk + nc == int(mask.sum())
        print(f"{name:<8} {who} 기준선 {thr:.4f} 남김 {nk} 지움 {nc} ({pct(nc / mask.sum())}) 칸별 남김 {keep.tolist()} 지움 {cut.tolist()}")
        if i == 0:
            ax.text(0.5, 1.27, f"{name} ({sub})", transform=ax.transAxes, ha="center", va="bottom", fontsize=11, color=INK)
        ax.text(0.5, 1.05, f"{who} {mask.sum()}장 중 {nc}장 지움 ({pct(nc / mask.sum())})", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=9.8, color=INK)
        ax.set_facecolor(BG)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, YMAX)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        if i == 1:
            ax.set_xlabel(f"기준선 {thr:.2f}보다 높으면 지움", color=INK2, fontsize=9, labelpad=5)
axes[0][0].set_ylabel("진짜 사람 (장)\n적게 지울수록 좋음", color=INK, fontsize=9.5, linespacing=1.5)
axes[1][0].set_ylabel("오탐 (장)\n많이 지울수록 좋음", color=INK, fontsize=9.5, linespacing=1.5)
fig.tight_layout(w_pad=1.6, h_pad=2.2, rect=(0, 0.075, 1, 0.97))
fig.text(0.5, 0.062, "가로: '사람 아님' 점수 (0 = 사람 같음, 1 = 사람 아닌 것 같음)      점선: 지우는 기준선", ha="center", color=INK2, fontsize=9)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc=C_PERSON), Patch(fc=C_PERSON, alpha=0.32), Patch(fc=C_NOT), Patch(fc=C_NOT, alpha=0.32)],
           labels=["지운 사람", "남은 사람", "지운 오탐", "못 지운 오탐"], loc="lower center", ncol=4, frameon=False, labelcolor=INK,
           fontsize=9.5, handlelength=1.2, handletextpad=0.5, columnspacing=1.8, bbox_to_anchor=(0.5, 0.0))
fig.savefig(OUT, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
print(f"저장: {OUT}")
