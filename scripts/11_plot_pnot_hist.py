"""README 그림: 시험 영상 '사람 아님' 점수(p_not) 분포 - 최종 비교 대상 3개 모델.

위 줄은 진짜 사람, 아래 줄은 오탐. 점선은 시험 영상의 사람 손실이 5%를 넘지 않게 맞춘 비교용 기준선
(05_compare.py의 removal_at과 같은 계산: 사람 p_not의 95% 분위수보다 크면 지움).
사용법: python scripts/11_plot_pnot_hist.py [--theme dark]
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
OUT = "docs/img/pnot_hist_test02.png"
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


def load(tag):
    r = list(csv.DictReader(open(f"runs/eval/omnijev_{tag}.csv")))
    return np.array([x["label"] == "not_person" for x in r]), np.array([float(x["p_not"]) for x in r])


def pct(v):
    return f"{100 * v:.1f}".rstrip("0").rstrip(".") + "%"


BINS = np.linspace(0, 1, 11)
fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.9), dpi=200, sharex=True, sharey=True)
for j, (tag, name, sub) in enumerate(MODELS):
    y, p = load(tag)
    thr = float(np.quantile(p[~y], 0.95))
    for i, (mask, color, word) in enumerate(((~y, C_PERSON, "잃음"), (y, C_NOT, "지움"))):
        ax = axes[i][j]
        n, _ = np.histogram(p[mask], bins=BINS)
        ax.bar(BINS[:-1] + 0.05, n, width=0.088, color=color, zorder=3)
        ax.axvline(thr, color=INK, lw=1.2, ls=(0, (3, 2)), zorder=4)
        cut = int((p[mask] > thr).sum())
        print(f"{name:<8} {'사람' if i == 0 else '오탐'} 기준선 {thr:.4f} 초과 {cut}장 ({pct(cut / mask.sum())}) 칸별 {n.tolist()}")
        label = f"{'사람' if i == 0 else '오탐'} {cut}장 {word} ({pct(cut / mask.sum())})"
        ax.set_title(f"{name} ({sub})\n{label}" if i == 0 else label, fontsize=10.5, color=INK, pad=6, linespacing=1.6)
        ax.set_facecolor(BG)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 200)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
axes[0][0].set_ylabel("진짜 사람 (장)", color=INK, fontsize=9.5)
axes[1][0].set_ylabel("오탐 (장)", color=INK, fontsize=9.5)
fig.supxlabel("'사람 아님' 점수   (← 사람 같음 · 사람 아닌 것 같음 →)   점선: 기준선, 오른쪽은 지움", color=INK2, fontsize=9)
fig.tight_layout(w_pad=1.6, h_pad=1.4)
fig.savefig(OUT, facecolor=BG)
print(f"저장: {OUT}")
