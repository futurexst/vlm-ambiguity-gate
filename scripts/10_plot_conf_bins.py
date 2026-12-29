"""README 그림: YOLO 신뢰도 구간별 오탐 비율 (VLM 호출 구간 0.25~0.6 근거)."""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

# 한글 글꼴: 설치된 것 중 앞에서부터 사용
from matplotlib import font_manager
_have = {f.name for f in font_manager.fontManager.ttflist}
_font = next((n for n in ("NanumSquare", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic") if n in _have), None)
if _font is None:
    raise SystemExit("[중단] 한글 글꼴이 없습니다. 예: sudo apt install fonts-nanum")
plt.rcParams["font.family"] = _font
plt.rcParams["axes.unicode_minus"] = False

SEQS = [("02", "#257de0"), ("04", "#f47230"), ("09", "#00b894")]   # 색 순서 고정
EDGES = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 1.00]
OUT = "docs/img/fp_ratio_by_conf.png"
INK, INK2, GRID, BAND = "#222222", "#666666", "#e6e6e6", "#e8ecf0"

# --theme dark : 다크 모드용 그림 (*_dark.png). 기본은 라이트(연회색 배경)
import sys
DARK = "--theme" in sys.argv and sys.argv[sys.argv.index("--theme") + 1] == "dark"
BG = "#161b22" if DARK else "#f6f8fa"
_DC = {"#257de0": "#338ced", "#f47230": "#e76624", "#00b894": "#00a888", "#f2a600": "#d28e05"}
if DARK:
    INK, INK2, GRID, BAND = "#efefef", "#9c9c9c", "#30363d", "#21262d"
    SEQS = [(q, _DC[c]) for q, c in SEQS]
    OUT = OUT.replace(".png", "_dark.png")

fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
nb, w = len(EDGES) - 1, 0.26
xs = np.arange(nb)
print(f"{'seq':<4}" + "".join(f"{f'{a:.2f}-{b:.2f}':>11}" for a, b in zip(EDGES[:-1], EDGES[1:])))
for k, (seq, color) in enumerate(SEQS):
    rows = list(csv.DictReader(open(f"runs/eval/MOT17-{seq}-FRCNN_yolo11n_1280_labeled.csv")))
    conf = np.array([float(r["conf"]) for r in rows])
    st = np.array([r["status"] for r in rows])
    ratio, cells = [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (conf >= a) & (conf < b if b < 1.0 else conf <= b)
        fp, tp = ((st == "FP") & m).sum(), ((st == "TP") & m).sum()
        r = fp / (fp + tp) if fp + tp else np.nan
        ratio.append(r)
        cells.append(f"{r:>6.0%} n={fp + tp:<3}" if fp + tp else f"{'-':>11}")
    print(f"{seq:<4}" + "".join(f"{c:>11}" for c in cells))
    ax.bar(xs + (k - 1) * w, ratio, w - 0.02, color=color, label=f"MOT17 {seq}번 영상", zorder=3)

ax.axvspan(-0.5, 6.5, color=BAND, zorder=0)            # 0.25~0.6 = 앞의 7개 구간
ax.text(3.0, 1.0, "이 구간만 VLM에 다시 묻기 (0.25~0.6)", ha="center", va="top",
        fontsize=8, color=INK2)
ax.set_xticks(xs)
ax.set_xticklabels([f"{a:.2f}-{b:.2f}" for a, b in zip(EDGES[:-1], EDGES[1:])],
                   rotation=0, fontsize=7, color=INK2)
ax.set_xlim(-0.5, nb - 0.5)
ax.set_ylim(0, 1.0)
ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
ax.set_xlabel("YOLO가 확신하는 정도 (신뢰도)", color=INK)
ax.set_ylabel("잘못 잡은 박스의 비율", color=INK)
ax.set_title("YOLO가 덜 확신할수록 잘못 잡은 박스가 많다",
             fontsize=10, color=INK, loc="left")
ax.grid(axis="y", color=GRID, lw=0.8, zorder=1)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(INK2)
ax.tick_params(colors=INK2, labelsize=8)
ax.legend(loc="upper right", fontsize=8, frameon=False, labelcolor=INK)
fig.tight_layout()
ax.set_facecolor(BG)
fig.savefig(OUT, facecolor=BG)
print(f"\n저장: {OUT}")
