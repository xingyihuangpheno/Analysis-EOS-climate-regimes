#!/usr/bin/env python3
"""Figure 4: evaluation and projection of CDD, CDDTP, SIAM and SIAMTP by climate regime."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
METRICS_CSV = ROOT / "data/processed/model_evaluation/cv_metrics_random8.csv"
PROJ_DIR = ROOT / "data/processed/projections"
OUT = ROOT / "figures/main/Fig4.png"

MODELS = ["CDD", "CDDTP", "SIAM", "SIAMTP"]
LO_FLOOR = 0.0   # lowest y of the evaluation axes
COLORS = ["#a3d4e1", "#2f7fb8", "#ea9e87", "#b4473a"]
INK = "#222"
REGIONS = [("cold-dry", "Cold-dry regions"), ("hot-dry", "Hot-dry regions"), ("wet", "Wet regions")]
SSPS = [("ssp245", "SSP2-4.5"), ("ssp585", "SSP5-8.5")]
YF = np.arange(2025, 2101)
YCOLS = [f"y{y}" for y in YF]

FS_TICK, FS_LABEL, FS_TITLE, FS_PANEL, FS_STAR = 13, 15, 17, 21, 13
plt.rcParams.update({"xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK})


def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


def bars(ax, x, pos=range(4), width=0.8, zero=False, annotate=True):
    """Mean bars with an upper 2 SE whisker; significance stars when annotate is True."""
    pos = np.asarray(list(pos), float)
    mu = x.mean().to_numpy()
    err = (2 * x.std(ddof=1) / np.sqrt(x.count())).to_numpy()
    top, bot = (mu + err).max(), (mu - err).min()
    lo = 0 if zero else max(bot - 0.08 * (top - bot), LO_FLOOR)
    hi = top + (0.25 if annotate else 0.12) * (top - lo)
    ax.bar(pos, mu, color=COLORS, width=width, edgecolor="white", linewidth=1)
    cap = 0.18 * width
    ax.vlines(pos, mu, mu + err, color=INK, lw=0.9)
    ax.hlines(mu + err, pos - cap, pos + cap, color=INK, lw=0.9)
    if annotate:
        span = hi - lo
        for a, b in [(0, 1), (2, 3)]:
            s = stars(stats.ttest_rel(x[MODELS[a]], x[MODELS[b]], nan_policy="omit").pvalue)
            if s:
                y = max(mu[a] + err[a], mu[b] + err[b]) + 0.02 * span
                ax.text((pos[a] + pos[b]) / 2, y, s, ha="center", va="bottom", fontsize=FS_STAR)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))


def load_projection(ssp):
    d = pd.read_csv(PROJ_DIR / f"eos_{ssp}_2025_2100.csv")
    never = d.loc[d.not_reached >= len(YF), "pixel"].unique()
    d = d[~d.pixel.isin(never)]
    complete = d.groupby("pixel").model.nunique()
    return d[d.pixel.isin(complete[complete == 4].index)]


def evaluation_panel(ax, m, j, title):
    akge = ax.twinx()
    pr, pk = np.arange(4) * 0.9, np.arange(4) * 0.9 + 4.2
    bars(ax, m.pivot(index="pixel", columns="model", values="rmse")[MODELS].dropna(), pos=pr, width=0.72)
    bars(akge, m.pivot(index="pixel", columns="model", values="kge")[MODELS].dropna(), pos=pk, width=0.72)
    ax.axvline(3.45, color="#999", lw=0.8, ls=(0, (3, 3)))
    ax.set_xlim(-0.6, pk[-1] + 0.6)
    ax.set_xticks([pr.mean(), pk.mean()])
    ax.set_xticklabels(["RMSE", "KGE"], fontsize=FS_LABEL)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("RMSE (days)" if j == 0 else "", fontsize=FS_LABEL)
    akge.set_ylabel("KGE" if j == 2 else "", fontsize=FS_LABEL)
    ax.set_title(title, fontsize=FS_TITLE)


SMOOTH = 5     # years, centred moving average of the projection lines


def projection_panel(ax, d, label):
    lines = [d[d.model == m][YCOLS[1:]].mean().rolling(SMOOTH, center=True, min_periods=3).mean().to_numpy()
             for m in MODELS]     # 2026-2100
    for y, c in zip(lines, COLORS):
        ax.plot(YF[1:], y, color=c, lw=2)
    lo, hi = min(map(np.nanmin, lines)), max(map(np.nanmax, lines))
    # space for the inset
    yr = YF[1:]
    under = (yr >= 2026 + 0.1 * 74) & (yr <= 2026 + 0.53 * 74)
    peak = max(np.nanmax(y[under]) for y in lines)
    lo2 = lo - 0.03 * (hi - lo)
    ax.set_ylim(lo2, max(hi + 0.04 * (hi - lo), lo2 + (peak - lo2) / 0.63))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlim(2026, 2100)
    ax.set_xticks([2026, 2050, 2075, 2100])
    ax.text(0.98, 0.03, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=14)
    ins = ax.inset_axes([0.19, 0.66, 0.32, 0.3])
    bars(ins, d.pivot(index="pixel", columns="model", values="delay")[MODELS], zero=True, annotate=False)
    ins.set_xticks([])
    ins.yaxis.set_major_locator(MaxNLocator(3))
    ins.set_ylabel("EOS delays (days)", fontsize=11)
    ins.tick_params(labelsize=10.5)


def main():
    metrics = pd.read_csv(METRICS_CSV)
    proj = {ssp: load_projection(ssp) for ssp, _ in SSPS}
    fig = plt.figure(figsize=(16, 15))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.72, 1, 1], hspace=0.17, wspace=0.3,
                          left=0.06, right=0.99, top=0.97, bottom=0.05)
    for j, (reg, title) in enumerate(REGIONS):
        ax = fig.add_subplot(gs[0, j])
        evaluation_panel(ax, metrics[metrics.region == reg], j, title)
        if j == 0:
            ax.text(-0.2, 1.03, "a", transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold")
        for i, (ssp, label) in enumerate(SSPS):
            ax = fig.add_subplot(gs[i + 1, j])
            projection_panel(ax, proj[ssp][proj[ssp].region == reg], label)
            if j == 0:
                ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
                ax.text(-0.2, 1.03, "bc"[i], transform=ax.transAxes, fontsize=FS_PANEL, fontweight="bold")
            if i == 1:
                ax.set_xlabel("Year", fontsize=FS_LABEL)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, MODELS, loc="lower center", ncol=4, frameon=False, fontsize=16, bbox_to_anchor=(0.5, -0.035))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=500, bbox_inches="tight")
    print("Saved", OUT)


if __name__ == "__main__":
    main()
