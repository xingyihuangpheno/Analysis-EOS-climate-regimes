#!/usr/bin/env python3
"""Fig. S9: EOS across warming treatments at SPRUCE (2016-2023)."""
import glob
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = ROOT / "data/raw/spruce_data/WEW_Complete_Environ_20240328"
PHENO_FP = ROOT / "data/raw/spruce_data/ORNL_PhenoCam/Phenology_TransitionDates_3day_2015_2023.csv"
OUT_DIR = ROOT / "figures/supplementary"
OUT_STEM = "Fig_S9"

ELEVATED_PLOTS = [4, 10, 11, 16, 19]
TEMP_MAPPING = {
    2: "Ambient", 4: "+4.5", 5: "Ambient", 6: "Control", 7: "Ambient", 8: "+6.75",
    9: "Ambient", 10: "+9", 11: "+2.25", 13: "+4.5", 14: "Ambient", 15: "Ambient",
    16: "+6.75", 17: "+9", 19: "Control", 20: "+2.25", 21: "Ambient",
}
TEMP_NUMERIC_MAP = {"Control": 0, "+2.25": 2.25, "+4.5": 4.5, "+6.75": 6.75, "+9": 9}
COLORS = ["#8ec1da", "#cde1ec", "#ededed", "#f6d6c2", "#d47264"]

FS_LABEL = 13
FS_TICK = 11.5
FS_NUM = 11.5
FS_TITLE = 14


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_envir():
    """Annual mean air temperature per plot; used only to keep plots that have environmental data."""
    dfs = []
    for fp in glob.glob(str(ENV_DIR / "*Complete_Environ_20240328.csv")):
        df = pd.read_csv(fp, comment="#", usecols=["TIMESTAMP", "TA_2_0__1", "Plot", "Temp_target", "CO2_trmt"])
        dfs.append(df[["TIMESTAMP", "TA_2_0__1", "Plot", "Temp_target", "CO2_trmt"]])
    data = pd.concat(dfs, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["TIMESTAMP"].str.strip(), errors="coerce")
    mask = data["timestamp"].isna()
    if mask.any():
        ext = data.loc[mask, "TIMESTAMP"].str.strip().str.extract(
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", expand=False)
        data.loc[mask, "timestamp"] = pd.to_datetime(ext, errors="coerce")
    data["year"] = data["timestamp"].dt.year
    data_clean = data.dropna(subset=["timestamp", "TA_2_0__1"])
    df_annual = data_clean.groupby(["year", "Plot"])["TA_2_0__1"].mean().reset_index()
    df_annual.rename(columns={"TA_2_0__1": "annual_temp"}, inplace=True)
    pivot_df = df_annual.pivot(index="Plot", columns="year", values="annual_temp")
    pivot_df.columns = [f"annual_temp_{int(y)}" for y in pivot_df.columns]
    return pivot_df.reset_index().rename(columns={"Plot": "plot"})


def load_transitions():
    df = pd.read_csv(PHENO_FP)
    sos = df[df["direction"] == "rising"].pivot_table(index=["veg_type", "plot"], columns="year",
                                                      values="transition_doy")
    sos.columns = ["sos_" + str(c) for c in sos.columns]
    eos = df[df["direction"] == "falling"].pivot_table(index=["veg_type", "plot"], columns="year",
                                                       values="transition_doy")
    eos.columns = ["eos_" + str(c) for c in eos.columns]
    return pd.merge(sos.reset_index(), eos.reset_index(), on=["veg_type", "plot"], how="outer")


def select(result_df, df_envir, co2_level, veg_type=None):
    df_pheno = result_df if veg_type is None else result_df[result_df["veg_type"] == veg_type]
    df_pheno = df_pheno.merge(df_envir, on="plot", how="inner")
    df_pheno["co2_level"] = np.where(df_pheno["plot"].isin(ELEVATED_PLOTS), "elevated", "ambient")
    return df_pheno[df_pheno["co2_level"] == co2_level]


def treatment_groups(df_pheno):
    """EOS (2016-2023) grouped by warming treatment."""
    df_pheno = df_pheno.drop(columns=["eos_2015"], errors="ignore").copy()
    df_pheno["Temperature"] = df_pheno["plot"].map(TEMP_MAPPING)
    df_pheno["Temp_numeric"] = df_pheno["Temperature"].map(TEMP_NUMERIC_MAP)
    eos_cols = [c for c in df_pheno.columns if c.startswith("eos_")]
    df_long = df_pheno.melt(id_vars=["plot", "Temp_numeric"], value_vars=eos_cols,
                            var_name="Year", value_name="EOS").dropna()
    return df_long.groupby("Temp_numeric")["EOS"].apply(list).reset_index()


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def draw_treatment_box(ax, groups, ylim, yticks, ylabel=True, xlabel=True, show_yticklabels=True):
    data = groups["EOS"].tolist()
    positions = range(len(groups))
    means = groups["EOS"].apply(np.mean)

    bp = ax.boxplot(data, positions=positions, patch_artist=True,
                    medianprops=dict(color="black"), capprops=dict(visible=False),
                    showfliers=False)
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
    ax.scatter(positions, means, color="black", marker="x", s=100, label="Mean", zorder=5)

    for i, mean in enumerate(means):
        xy = bp["whiskers"][2 * i].get_xydata()  # lower whisker
        ax.text(xy[0, 0], np.min(xy[:, 1]) - 0.5, f"{mean:.0f}", color="black",
                ha="center", va="top", fontsize=FS_NUM)

    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"+{t}" for t in groups["Temp_numeric"]], fontsize=FS_TICK)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    if not show_yticklabels:
        ax.set_yticklabels([])
    if xlabel:
        ax.set_xlabel("Temperature Treatment (°C)", fontsize=FS_LABEL)
    if ylabel:
        ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
    print("  n =", sum(len(d) for d in data), " means:",
          ", ".join(f"{t:g}:{m:.1f}" for t, m in zip(groups["Temp_numeric"], means)))


def main():
    t0 = time.time()
    df_envir = load_envir()
    print(f"Environ data loaded in {time.time() - t0:.1f}s; plots: {sorted(df_envir['plot'].unique())}")
    result_df = load_transitions()

    panels = [
        # letter, title (mathtext), groups, ylim, yticks, ylabel, xlabel, show ytick labels
        ("a", r"CO$_2$ elevated (+500 ppm above ambient)",
         treatment_groups(select(result_df, df_envir, "elevated")),
         (255, 340), [260, 280, 300, 320, 340], True, False, True),
        ("b", r"$\it{Larix\ laricina}$, ambient CO$_2$",
         treatment_groups(select(result_df, df_envir, "ambient", "DN")),
         (270, 340), [280, 300, 320, 340], False, False, True),
        ("c", r"$\it{Picea\ mariana}$, ambient CO$_2$",
         treatment_groups(select(result_df, df_envir, "ambient", "EN")),
         (270, 340), [280, 300, 320, 340], True, True, True),
        ("d", r"Shrub layer, ambient CO$_2$",
         treatment_groups(select(result_df, df_envir, "ambient", "SH")),
         (270, 340), [280, 300, 320, 340], False, True, False),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    for ax, (letter, title, groups, ylim, yticks, ylab, xlab, ytl) in zip(axes.flat, panels):
        print(f"Panel {letter}: {title}")
        draw_treatment_box(ax, groups, ylim, yticks, ylabel=ylab, xlabel=xlab, show_yticklabels=ytl)
        ax.set_title(r"$\bf{" + letter + "}$  " + title, loc="left", fontsize=FS_TITLE, pad=12, x=-0.13)

    fig.tight_layout(h_pad=2.0, w_pad=2.5)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp, f"(total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
