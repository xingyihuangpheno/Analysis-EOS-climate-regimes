#!/usr/bin/env python3
"""Fig. S4: EOS across temperature for site networks."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
PHENOCAM_FP = ROOT / "data/raw/phenocam_data/tables/phenocam.csv"
FLUX_FP = ROOT / "data/raw/flux_data/tables/flux_50.csv"
OUT_DIR = ROOT / "figures/supplementary"
OUT_STEM = "Fig_S4"

PHENOCAM_THRESHOLD = 0.8
FLUX_THRESHOLD = 1.0
DRY_COLOR = "#e03c31"

FS_LABEL = 13
FS_TICK = 11.5
FS_ANNOT = 11.5
FS_TITLE = 14
FS_LEG = 12


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_phenocam():
    df = pd.read_csv(PHENOCAM_FP)
    df = df[df["veg_type"].isin(["EN", "DB", "DN"])]
    return df[df["latitude"] >= 30]


def load_flux():
    df = pd.read_csv(FLUX_FP)
    return df[df["latitude"] >= 30]


def longterm_means(df):
    """Per-site long-term EOS, MAT and MAP over the years with EOS."""
    eos_cols = [c for c in df.columns if c.startswith("eos_") and c != "eos_code"]
    annual_t_cols = [c for c in df.columns if c.startswith("annual_t_")]
    annual_p_cols = [c for c in df.columns if c.startswith("annual_p_")]

    eos_years = [int(c.split("_")[1]) for c in eos_cols]
    t_map = {int(c.split("_")[2]): c for c in annual_t_cols}
    p_map = {int(c.split("_")[2]): c for c in annual_p_cols}
    common_years = [y for y in eos_years if y in t_map and y in p_map]

    eos_mat = df[[f"eos_{y}" for y in common_years]].to_numpy(dtype=float)
    t_mat = df[[t_map[y] for y in common_years]].to_numpy(dtype=float)
    p_mat = df[[p_map[y] for y in common_years]].to_numpy(dtype=float)
    t_mat[np.isnan(eos_mat)] = np.nan
    p_mat[np.isnan(eos_mat)] = np.nan
    with np.errstate(all="ignore"):
        mean_eos = np.nanmean(eos_mat, axis=1)
        mean_t = np.nanmean(t_mat, axis=1)
        mean_p = np.nanmean(p_mat, axis=1)

    df_out = df.copy()
    df_out["longterm_eos"] = mean_eos
    df_out["longterm_annual_t"] = mean_t
    if np.nanmean(df_out["longterm_annual_t"]) > 100:
        df_out["longterm_annual_t"] = df_out["longterm_annual_t"] - 273.15  # K -> °C
    df_out["longterm_annual_p"] = mean_p
    return df_out[(df_out["longterm_eos"] > 200) & np.isfinite(df_out["longterm_annual_t"])
                  & np.isfinite(df_out["longterm_annual_p"])].copy()


def quadratic_regression(x, y):
    X = sm.add_constant(pd.DataFrame({"x": x, "x2": x ** 2}))
    return sm.OLS(y, X, missing="drop").fit()


def format_p(p):
    if p < 0.01:
        return "< 0.01"
    if p < 0.05:
        return "< 0.05"
    return f"= {p:.2f}"


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def draw_eos_vs_temp(ax, df, threshold, name, ylabel=True):
    df_out = longterm_means(df)
    red_mask = df_out["longterm_annual_p"] <= threshold
    gray_mask = ~red_mask
    red_model = quadratic_regression(df_out.loc[red_mask, "longterm_annual_t"],
                                     df_out.loc[red_mask, "longterm_eos"])

    ax.scatter(df_out.loc[gray_mask, "longterm_annual_t"], df_out.loc[gray_mask, "longterm_eos"],
               color="gray", s=35, alpha=0.5, edgecolor="none", label="Wet sites")
    ax.scatter(df_out.loc[red_mask, "longterm_annual_t"], df_out.loc[red_mask, "longterm_eos"],
               color=DRY_COLOR, s=35, alpha=0.5, edgecolor="none", label="Dry sites")

    x_group = df_out.loc[red_mask, "longterm_annual_t"].dropna()
    if len(x_group) > 1:
        x_vals = np.linspace(x_group.min(), x_group.max(), 200)
        X_pred = sm.add_constant(pd.DataFrame({"x": x_vals, "x2": x_vals ** 2}))
        ps = red_model.get_prediction(X_pred).summary_frame(alpha=0.05)
        ax.plot(x_vals, ps["mean"], color=DRY_COLOR, linewidth=2)
        ax.fill_between(x_vals, ps["mean_ci_lower"], ps["mean_ci_upper"], color=DRY_COLOR, alpha=0.15)

    ax.text(0.03, 0.97,
            f"R² = {red_model.rsquared:.2f}\np(t²) {format_p(red_model.pvalues['x2'])}\n"
            f"p(t)  {format_p(red_model.pvalues['x'])}",
            color=DRY_COLOR, transform=ax.transAxes, fontsize=FS_ANNOT, va="top")
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    if ylabel:
        ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    print(f"{name}: n sites={len(df_out)} (dry={int(red_mask.sum())}, wet={int(gray_mask.sum())}); "
          f"R²={red_model.rsquared:.3f}, p(t)={red_model.pvalues['x']:.4g}, "
          f"p(t²)={red_model.pvalues['x2']:.4g}")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    draw_eos_vs_temp(axes[0], load_phenocam(), PHENOCAM_THRESHOLD, "PhenoCam")
    draw_eos_vs_temp(axes[1], load_flux(), FLUX_THRESHOLD, "FLUXNET", ylabel=False)

    for ax, letter, title in zip(axes, "ab", ["PhenoCam", "FLUXNET"]):
        ax.set_title(r"$\bf{" + letter + "}$, " + title, loc="left", fontsize=FS_TITLE, pad=12, x=-0.13)

    handles = [Line2D([], [], marker="o", ls="none", markersize=8, markeredgecolor="none",
                      markerfacecolor=c, alpha=0.7, label=l)
               for c, l in [(DRY_COLOR, "Dry sites"), ("gray", "Wet sites")]]
    fig.tight_layout(w_pad=3.0)
    axes[1].legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
                   frameon=False, fontsize=FS_LEG, handletextpad=0.2, columnspacing=1.2,
                   borderaxespad=0.3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp)


if __name__ == "__main__":
    main()
