"""README 그림: 시험 영상 p_not 분포 - OmniJev 최종 vs OpenAI Decisions API(P1)."""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [("runs/eval/omnijev_headft_i2p1.csv", "OmniJev + head fine-tune (final)"),
          ("runs/eval/omnijev_openai_luna.csv", "OpenAI Decisions API (P1)")]
VAL = "runs/eval/omnijev_val10_headft_i2p1.csv"
OUT = "docs/img/pnot_hist_test02.png"
C_PERSON, C_NOT = "#257de0", "#f47230"
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"

# --theme dark : 다크 모드용 그림 (*_dark.png). 기본은 라이트(연회색 배경)
import sys
DARK = "--theme" in sys.argv and sys.argv[sys.argv.index("--theme") + 1] == "dark"
BG = "#161b22" if DARK else "#f6f8fa"
_DC = {"#257de0": "#338ced", "#f47230": "#e76624", "#00b894": "#00a888", "#f2a600": "#d28e05"}
if DARK:
    INK, INK2, GRID = "#efefef", "#9c9c9c", "#30363d"
    C_PERSON, C_NOT = _DC[C_PERSON], _DC[C_NOT]
    OUT = OUT.replace(".png", "_dark.png")
BINS = np.linspace(0, 1, 21)


def load(p):
    r = list(csv.DictReader(open(p)))
    return np.array([x["label"] == "not_person" for x in r], int), np.array([float(x["p_not"]) for x in r])


yv, pv = load(VAL)
thr = float(np.quantile(pv[yv == 0], 0.90))     # README 운영 기준값 (p_not > 0.937)

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=200, sharey=True)
for ax, (path, title) in zip(axes, PANELS):
    y, p = load(path)
    for lab, color, name in ((0, C_PERSON, "real person"), (1, C_NOT, "false positive")):
        ax.hist(p[y == lab], bins=BINS, histtype="step", lw=2, color=color,
                label=f"{name} (n={int((y == lab).sum())})", zorder=3)
    at0 = (p == 0).mean()
    print(f"{title:<34} p_not=0.00 비율 {at0:.1%} ({int((p == 0).sum())}/{len(p)})")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlim(0, 1)
    ax.set_xlabel("p_not (probability of 'not person')", color=INK, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    if path.endswith("headft_i2p1.csv"):
        ax.axvline(thr, color=INK2, lw=1, ls=(0, (3, 3)), zorder=2)
        ax.text(thr - 0.02, 0.70, f"remove if p_not > {thr:.3f}", ha="right", va="top",
                fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
    else:
        ax.text(0.12, 0.97, f"{at0:.0%} of crops at p_not = 0.00", ha="left", va="top",
                fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
axes[0].set_ylabel("crops", color=INK, fontsize=8)
axes[0].legend(loc="upper left", fontsize=7, frameon=False, labelcolor=INK)
fig.suptitle("MOT17-02 test (400 crops): where each model puts p_not", fontsize=10,
             color=INK, x=0.01, ha="left")
fig.tight_layout()
for _a in axes:
    _a.set_facecolor(BG)
fig.savefig(OUT, facecolor=BG)
print(f"저장: {OUT}")
