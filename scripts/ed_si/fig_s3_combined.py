#!/usr/bin/env python3
"""Fig. S3: EOS across MAT for three PEP725 species (1951-2016), dry vs wet sites."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from _pep_common import draw_pep_trend
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
PEP_FP = ROOT / "data/raw/pep725_data/tables/pep725_revised_06052026.csv"
OUT_DIR = ROOT / "figures/supplementary"
OUT_STEM = "Fig_S3"

TEMP_MIN, TEMP_MAX = 5.0, 12.0
X_START = 8.0  # first MAT bin shown on the x axis (°C)
P_THRESHOLD = 1.0
MIN_SITES = 10
LOW_LABEL, HIGH_LABEL = "Dry regions", "Wet regions"
PALETTE = {LOW_LABEL: "#e03c31", HIGH_LABEL: "gray"}
HUE_ORDER = [LOW_LABEL, HIGH_LABEL]

SPECIES = [("Aesculus", "Aesculus hippocastanum"),
           ("Betula", "Betula pendula"),
           ("Quercus", "Quercus robur")]

# 55-day y range in every panel
YLIM = {"Aesculus": (263, 318), "Betula": (263, 318), "Quercus": (273, 328)}

FS_LABEL = 13
FS_TICK = 11
FS_TITLE = 14
FS_LEG = 11


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_pep():
    df_pep_raw = pd.read_csv(PEP_FP)
    df_pep_raw = df_pep_raw[df_pep_raw["species"] != "Fagus"].copy()

    eos_cols = [c for c in df_pep_raw.columns if c.startswith("eos_") and c != "eos_code"]
    temp_cols = [c for c in df_pep_raw.columns if c.startswith("annual_t_")]
    precip_cols = [c for c in df_pep_raw.columns if c.startswith("annual_p_")]

    df_eos = df_pep_raw.melt(id_vars=["PEP_ID", "species", "latitude"], value_vars=eos_cols,
                             var_name="Year", value_name="EOS")
    df_eos["Year"] = df_eos["Year"].str.replace("eos_", "").astype(int)
    df_temp = df_pep_raw.melt(id_vars=["PEP_ID", "species"], value_vars=temp_cols,
                              var_name="Year", value_name="Annual_Temp")
    df_temp["Year"] = df_temp["Year"].str.replace("annual_t_", "").astype(int)
    df_precip = df_pep_raw.melt(id_vars=["PEP_ID", "species"], value_vars=precip_cols,
                                var_name="Year", value_name="Annual_Precip")
    df_precip["Year"] = df_precip["Year"].str.replace("annual_p_", "").astype(int)

    merged = pd.merge(df_eos, df_temp, on=["PEP_ID", "species", "Year"])
    merged = pd.merge(merged, df_precip, on=["PEP_ID", "species", "Year"])
    merged = merged.dropna(subset=["EOS", "Annual_Temp", "Annual_Precip"])
    if merged["Annual_Temp"].mean() > 200:
        merged["Annual_Temp"] = merged["Annual_Temp"] - 273.15

    site = (merged.groupby(["PEP_ID", "species"])
            .agg({"EOS": "mean", "Annual_Temp": "mean", "Annual_Precip": "mean"})
            .reset_index()
            .rename(columns={"EOS": "mean_EOS", "Annual_Temp": "mean_Temp",
                             "Annual_Precip": "mean_Precip"}))
    site = site[(site["mean_Temp"] >= TEMP_MIN) & (site["mean_Temp"] <= TEMP_MAX)].copy()

    bin_edges = np.arange(TEMP_MIN, TEMP_MAX + 0.5, 0.5)
    bin_labels = [f"{bin_edges[i]:.1f}" for i in range(len(bin_edges) - 1)]
    site["Temp_Bin"] = pd.cut(site["mean_Temp"], bins=bin_edges, labels=bin_labels, include_lowest=True)
    site = site.dropna(subset=["Temp_Bin"])
    site["Precip_Group"] = np.where(site["mean_Precip"] <= P_THRESHOLD, LOW_LABEL, HIGH_LABEL)

    chunks = []
    for _, g in site.groupby(["species", "Precip_Group", "Temp_Bin"], observed=False):
        chunks.append(g if len(g) >= MIN_SITES else g.iloc[0:0])
    trimmed_with_p = pd.concat(chunks, ignore_index=True)
    return trimmed_with_p, merged


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def draw_precip_split_panel(ax, data, ylim, ylabel=True):
    draw_pep_trend(ax, data, PALETTE[LOW_LABEL], x_start=X_START, fs_label=FS_LABEL, fs_tick=FS_TICK,
                   fs_annot=FS_LEG, ylabel=ylabel, err="sd", ms=10, mew=0, offset=0.07, ylim=ylim, ystep=10)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
    ax.tick_params(width=0.6)


def main():
    trimmed_with_p, merged = load_pep()
    sns.set_theme(style="ticks")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, (ax, (sp, full)) in enumerate(zip(axes, SPECIES)):
        sub = trimmed_with_p[trimmed_with_p["species"] == sp]
        draw_precip_split_panel(ax, sub, YLIM[sp], ylabel=(i == 0))
        genus, epithet = full.split()
        ax.set_title(r"$\bf{" + "abc"[i] + r"}$, $\it{" + genus + r"\ " + epithet + "}$",
                     loc="left", fontsize=FS_TITLE, pad=10, x=-0.1)
        keys = sub[["PEP_ID", "species"]].drop_duplicates()
        n_sy = len(merged.merge(keys, on=["PEP_ID", "species"], how="inner"))
        print(f"{full}: site means={len(sub)} "
              f"(dry={int((sub.Precip_Group == LOW_LABEL).sum())}, "
              f"wet={int((sub.Precip_Group == HIGH_LABEL).sum())}), site-years={n_sy}")

    fig.tight_layout(w_pad=2.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp)


if __name__ == "__main__":
    main()
