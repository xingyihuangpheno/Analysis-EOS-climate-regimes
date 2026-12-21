#!/usr/bin/env python3
"""Figure 3: effects of preseason temperature and precipitation on EOS from double machine learning (DML)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from scipy.stats import ttest_ind

ROOT = Path(__file__).resolve().parents[2]
FP_COEF = ROOT / "data/processed/dml/all_pixels_dml_TPRSOS.csv"
VEG_FP = ROOT / "data/raw/veg_class_data/tables/veg_class.csv"
OUT_DIR = ROOT / "figures/main"
OUT_STEM = "Fig3"

# Region definitions
P_THRESH_M = 1.0          # annual precipitation >= 1 m -> wet
MAT_SPLIT = 7.25          # dry pixels: cold-dry below, hot-dry at/above
FOREST_CLASSES = [12.0, 13.0, 14.0]  # panels a-c use these veg classes only

# MAT binning (panels a-c)
BAR_W = 1.3
MIN_N = 20
CD_LIM = (-6.5, 7.25)
HD_LIM = (7.25, 14.0)
W_LIM = (-4.5, 20.0)

COLORS = {"cold-dry": "#3B83C4", "hot-dry": "#e03c31", "wet": "gray"}
LABELS = {"cold-dry": "Cold-dry regions", "hot-dry": "Hot-dry regions", "wet": "Wet regions"}
REGIONS = ["cold-dry", "hot-dry", "wet"]
ALPHA = 0.8

FS_LABEL = 10
FS_TICK = 9
FS_LEG = 8.5
FS_PANEL = 13


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def classify_region(t, p):
    p_m = float(p) if float(p) < 20 else float(p) / 1000.0
    if p_m >= P_THRESH_M:
        return "wet"
    return "hot-dry" if float(t) > MAT_SPLIT else "cold-dry"


def load_data():
    coef = pd.read_csv(FP_COEF)
    coef["region"] = [classify_region(t, p) for t, p in zip(coef["annual_t"], coef["annual_p"])]
    # Panel d uses all pixels, split by region.
    region_dfs = {r: coef[coef["region"] == r].copy() for r in REGIONS}

    # Panels a-c use forest pixels only.
    if "veg_class" not in coef.columns and VEG_FP.exists():
        veg = pd.read_csv(VEG_FP)
        coef = coef.merge(veg[["latitude", "longitude", "veg_class"]],
                          on=["latitude", "longitude"], how="inner")
    df_plot = (coef[coef["veg_class"].isin(FOREST_CLASSES)].copy().reset_index(drop=True)
               if "veg_class" in coef.columns else coef.copy())
    df_plot["b_absT_minus_absP"] = df_plot["b_T"].abs() - df_plot["b_P"].abs()
    return df_plot, region_dfs


# ----------------------------------------------------------------------------
# Panels a-c: effects across MAT bins
# ----------------------------------------------------------------------------
def bin_to_three_degree(vals, anchor=MAT_SPLIT):
    vals = np.asarray(vals, dtype=float)
    return anchor + np.floor((vals - anchor) / 3.0) * 3.0 + 1.5


def binned_stats(x_vals, z_vals, bins, lims):
    mids, means, twose = [], [], []
    for xm in bins:
        if xm < lims[0] or xm > lims[1]:
            continue
        mask = (x_vals == xm) & np.isfinite(z_vals)
        n = int(mask.sum())
        if n >= MIN_N:
            mids.append(float(xm))
            means.append(float(np.nanmean(z_vals[mask])))
            twose.append(2.0 * float(np.nanstd(z_vals[mask])) / np.sqrt(n))
    return np.asarray(mids), np.asarray(means), np.asarray(twose)


def mat_series(df_plot, vkey):
    prcp_mm = df_plot["annual_p"] * 1000 if df_plot["annual_p"].max() < 10 else df_plot["annual_p"]
    mat = df_plot["annual_t"].to_numpy(float)
    dry = (prcp_mm < 1000).to_numpy()
    masks = {
        "cold-dry": dry & (mat < MAT_SPLIT),
        "hot-dry": dry & (mat >= MAT_SPLIT),
        "wet": ~dry,
    }
    lims = {"cold-dry": CD_LIM, "hot-dry": HD_LIM, "wet": W_LIM}
    x_all = bin_to_three_degree(mat)
    bins = np.unique(np.sort(x_all))
    z = df_plot[vkey].to_numpy(float)
    return {r: binned_stats(x_all[masks[r]], z[masks[r]], bins, lims[r]) for r in REGIONS}


def auto_ylim(series):
    vals = np.concatenate([np.r_[m - s, m + s] for _, m, s in series.values() if len(m)] or [np.array([])])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return -0.2, 0.4
    y0, y1 = float(vals.min()), float(vals.max())
    pad = 0.05 * max(y1 - y0, 0.1)
    return min(0.0, y0 - pad), max(0.0, y1 + pad)


def draw_mat_panel(ax, df_plot, vkey, ylabel, ylim=None, legend=False):
    series = mat_series(df_plot, vkey)
    for r in REGIONS:
        mids, mean, se2 = series[r]
        if not len(mids):
            continue
        offset = BAR_W / 2 if r == "wet" else -BAR_W / 2
        ax.bar(mids + offset, mean, width=BAR_W, yerr=se2, color=COLORS[r], alpha=ALPHA,
               ecolor="0.3", capsize=1.0, zorder=2, error_kw=dict(lw=0.8))

    all_mids = np.unique(np.concatenate([s[0] for s in series.values() if len(s[0])]))
    ax.axhline(0, color="black", lw=0.7, zorder=0)
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)

    pad = BAR_W + 0.4  # room for the outer bars
    xmin, xmax = all_mids.min() - pad, all_mids.max() + pad
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(np.arange(np.ceil(xmin / 6) * 6, np.floor(xmax / 6) * 6 + 1, 6))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))

    if ylim is None:
        ylim = auto_ylim(series)
        yr = ylim[1] - ylim[0]
        step = 0.1 if yr <= 0.6 else (0.2 if yr <= 2.0 else 0.5)
    else:
        step = 0.2
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(step))

    if legend:
        handles = [Patch(facecolor=COLORS[r], edgecolor="none", alpha=ALPHA, label=LABELS[r])
                   for r in REGIONS]
        ax.legend(handles=handles, frameon=False, fontsize=FS_LEG, loc="upper left")


# ----------------------------------------------------------------------------
# Panel d: regional means with significance stars
# ----------------------------------------------------------------------------
def mean_and_se(values):
    values = values.dropna()
    if len(values) == 0:
        return np.nan, 0.0
    if len(values) == 1:
        return float(values.iloc[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


def draw_regional_panel(ax, region_dfs, coef_names=("b_T", "b_P"), ylim=(-0.10, 0.25)):
    names = {"b_T": "Preseason T", "b_P": "Preseason P"}
    group_gap = 0.68
    width = 0.15
    x = np.arange(len(coef_names)) * group_gap
    offsets = (np.arange(len(REGIONS)) - (len(REGIONS) - 1) / 2.0) * width
    span = ylim[1] - ylim[0]

    stats = {}  # (i, j) -> (pos, mean, se, label_y, values)
    for j, r in enumerate(REGIONS):
        df = region_dfs[r]
        ms = [mean_and_se(df[c]) for c in coef_names]
        means = [m for m, _ in ms]
        ses = [s for _, s in ms]
        bars = ax.bar(x + offsets[j], means, width=width * 0.95, color=COLORS[r], alpha=ALPHA,
                      yerr=2 * np.asarray(ses), capsize=2.5, edgecolor="none",
                      error_kw=dict(ecolor="#333333", lw=0.8, capthick=0.8))
        for i, (bar, m, se) in enumerate(zip(bars, means, ses)):
            pos = bar.get_x() + bar.get_width() / 2.0
            num_pad = 0.018 * span
            if m >= 0:
                ly, va = m + 2 * se + num_pad, "bottom"
            else:
                ly, va = m - 2 * se - num_pad, "top"
            label = "0.00" if abs(m) < 5e-3 else f"{m:.2f}"
            ax.text(pos, ly, label, ha="center", va=va, fontsize=8, color="#222222")
            stats[(i, j)] = (pos, m, se, ly, df[coef_names[i]].dropna().to_numpy())

    step, tick, gap = 0.07 * span, 0.015 * span, 0.16 * span
    y_min, y_max = ylim
    for i, cname in enumerate(coef_names):
        hi = max([0.0] + [max(s[3], s[1] + 2 * s[2]) for (ii, _), s in stats.items() if ii == i and s[1] >= 0])
        lo = min([0.0] + [min(s[3], s[1] - 2 * s[2]) for (ii, _), s in stats.items() if ii == i and s[1] < 0])

        prev = -np.inf
        for k, (j1, j2) in enumerate([(0, 1), (1, 2)]):  # above bars
            p = ttest_ind(stats[(i, j1)][4], stats[(i, j2)][4], equal_var=False, nan_policy="omit").pvalue
            print(f"{cname} {REGIONS[j1]} vs {REGIONS[j2]}: p={p:.2e} {stars(p) or 'ns'}")
            if not stars(p):
                continue
            x1, x2 = stats[(i, j1)][0], stats[(i, j2)][0]
            y = max(stats[(i, j1)][3], stats[(i, j2)][3]) + 0.09 * span
            y = max(y, prev + step)
            prev = y
            ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], color="black", lw=0.8)
            ax.text((x1 + x2) / 2, y, stars(p), ha="center", va="bottom", fontsize=9)
            y_max = max(y_max, y + 1.2 * step)

        j1, j2 = 0, 2  # below bars
        p = ttest_ind(stats[(i, j1)][4], stats[(i, j2)][4], equal_var=False, nan_policy="omit").pvalue
        print(f"{cname} {REGIONS[j1]} vs {REGIONS[j2]} (below): p={p:.2e} {stars(p) or 'ns'}")
        if stars(p):
            x1, x2 = stats[(i, j1)][0], stats[(i, j2)][0]
            y = lo - 0.07 * span
            ax.plot([x1, x1, x2, x2], [y + tick, y, y, y + tick], color="black", lw=0.8)
            ax.text((x1 + x2) / 2, y - 0.005 * span, stars(p), ha="center", va="top", fontsize=9)
            y_min = min(y_min, y - 1.2 * step)

    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([names[c] for c in coef_names], fontsize=FS_LABEL)
    ax.set_ylabel("Effect size", fontsize=FS_LABEL)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylim(y_min, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.set_xlim(x[0] - 0.38, x[-1] + 0.38)


# ----------------------------------------------------------------------------
def main():
    df_plot, region_dfs = load_data()
    print("Panels a-c pixels:", len(df_plot))
    print("Panel d pixels:", {r: len(d) for r, d in region_dfs.items()})

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    draw_mat_panel(ax_a, df_plot, "b_T", "Effect size (T)", ylim=(-0.2, 0.4), legend=True)
    draw_mat_panel(ax_b, df_plot, "b_P", "Effect size (P)", ylim=(-0.2, 0.4))
    draw_mat_panel(ax_c, df_plot, "b_absT_minus_absP", "Effect size (|T|−|P|)")
    draw_regional_panel(ax_d, region_dfs)

    for ax, letter in zip(axes.flat, "abcd"):
        ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", va="bottom", ha="left")
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)

    fig.tight_layout(h_pad=2.0, w_pad=2.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png",):
        fp = OUT_DIR / f"{OUT_STEM}.{ext}"
        fig.savefig(fp, dpi=500, bbox_inches="tight")
        print("Saved", fp)


if __name__ == "__main__":
    main()
