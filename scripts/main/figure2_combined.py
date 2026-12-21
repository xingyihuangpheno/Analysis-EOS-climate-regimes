#!/usr/bin/env python3
"""Figure 2: EOS anomalies across preseason temperature and precipitation anomalies."""
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib import colors
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator
from scipy.stats import binned_statistic_2d

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures/main"
OUT_STEM = "Fig2"

GIMMS_PHENOLOGY_DIR = ROOT / "data/raw/satellite_data/images/PKU-GIMMS/phenology"
GIMMS_PHENOLOGY_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"
VEG_FP = ROOT / "data/raw/veg_class_data/tables/veg_class.csv"
CLIM_FP = ROOT / "data/raw/satellite_data/tables/phenology_climate/gimms.csv"
CLIM_TABLE_DIR = ROOT / "data/raw/climate_data/tables/climate_data"
PRESEASON_CACHE_DIR = ROOT / "data/processed/preseason_cache"
FP_PRESEASON_SELECTED = PRESEASON_CACHE_DIR / "forest_preseason_selected_tp.npz"

YEARS_PRE = list(range(1982, 2023))

# Region definitions
MAT_SPLIT = 7.25   # degC
P_WET = 1.0        # m/year

# Plot settings
T_BINS = np.arange(-3.8, 3.9, 0.1)
P_BINS = np.arange(-400, 420, 20)
CMAP = ListedColormap(
    ["#0b3c68", "#165188", "#2066a8", "#4d91c4", "#8ec1da",
     "#fbebe1", "#f6d6c2", "#d47264", "#c14d48", "#ae282c"]
)
NORM = colors.Normalize(vmin=-5, vmax=5, clip=True)
BAR_COLORS = {"Positive": "#d47264", "Negative": "#2066a8"}

FS_LABEL = 10
FS_TICK = 9
FS_PCT = 10
FS_TITLE = 11
FS_PANEL = 13


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_gimms_snowfilter_sos_eos(df, years):
    coords = list(zip(df["longitude"].values, df["latitude"].values))
    n = len(coords)
    sample_year = next(
        y for y in years
        if (GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=y)).exists()
    )
    with rasterio.open(GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=sample_year)) as src:
        transform = src.transform
        height, width = src.height, src.width

    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    for i, (lon, lat) in enumerate(coords):
        r, c = rasterio.transform.rowcol(transform, lon, lat)
        rows[i], cols[i] = r, c
    valid_rc = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)

    new_cols = {}
    for year in years:
        fp = GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=year)
        if not fp.exists():
            print(f"  missing phenology file: {fp}", flush=True)
            new_cols[f"sos_{year}"] = np.full(n, np.nan)
            new_cols[f"eos_{year}"] = np.full(n, np.nan)
            continue
        with rasterio.open(fp) as src:
            sos_band = src.read(1)
            eos_band = src.read(2)
        sos = np.full(n, np.nan, dtype=np.float32)
        eos = np.full(n, np.nan, dtype=np.float32)
        sos[valid_rc] = sos_band[rows[valid_rc], cols[valid_rc]]
        eos[valid_rc] = eos_band[rows[valid_rc], cols[valid_rc]]
        sos[~np.isfinite(sos)] = np.nan
        eos[~np.isfinite(eos)] = np.nan
        new_cols[f"sos_{year}"] = sos
        new_cols[f"eos_{year}"] = eos
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def _load_annual_climate_for_coords(lons, lats, years):
    key = set(zip(np.round(lons, 5), np.round(lats, 5)))
    years = set(int(y) for y in years)
    coords = pd.DataFrame({"longitude": lons, "latitude": lats})
    coords["_k"] = list(zip(np.round(coords["longitude"], 5), np.round(coords["latitude"], 5)))

    def load_chunked(paths, prefix):
        hits = []
        for fp in paths:
            cols = pd.read_csv(fp, nrows=0).columns
            ycols = [c for c in cols if c.startswith(prefix) and int(c.split("_")[-1]) in years]
            if not ycols:
                continue
            usecols = ["longitude", "latitude"] + ycols
            for chunk in pd.read_csv(fp, usecols=usecols, chunksize=200_000):
                mask = [
                    (round(lo, 5), round(la, 5)) in key
                    for lo, la in zip(chunk["longitude"], chunk["latitude"])
                ]
                sub = chunk.loc[mask]
                if len(sub):
                    hits.append(sub)
        if not hits:
            return coords[["longitude", "latitude"]].copy()
        df = pd.concat(hits, ignore_index=True)
        df["_k"] = list(zip(np.round(df["longitude"], 5), np.round(df["latitude"], 5)))
        ycols = [c for c in df.columns if c.startswith(prefix)]
        df = df.groupby("_k", as_index=False)[ycols].first()
        return coords[["_k"]].merge(df, on="_k", how="left")

    t_paths = [CLIM_TABLE_DIR / "temp/temp-1982-1999.csv", CLIM_TABLE_DIR / "temp/temp-2000-2024.csv"]
    p_paths = [CLIM_TABLE_DIR / "prcp/prcp-1982-1999.csv", CLIM_TABLE_DIR / "prcp/prcp-2000-2024.csv"]
    print("  loading annual T from climate tables...", flush=True)
    tdf = load_chunked(t_paths, "annual_t_")
    print("  loading annual P from climate tables...", flush=True)
    pdf = load_chunked(p_paths, "annual_p_")
    out = coords[["longitude", "latitude"]].copy()
    for c in tdf.columns:
        if c.startswith("annual_t_"):
            out[c] = tdf[c].values
    for c in pdf.columns:
        if c.startswith("annual_p_"):
            out[c] = pdf[c].values
    return out


def read_satellite_data_gimms():
    """GIMMS phenology and annual climate for forest pixels."""
    veg_class = pd.read_csv(VEG_FP)
    if not CLIM_FP.exists():
        print(f"  {CLIM_FP} missing - rebuilding annual T/P from climate tables", flush=True)
        forest = veg_class[veg_class["veg_class"].isin([11, 12, 13, 14])].copy()
        df_sat = _load_annual_climate_for_coords(
            forest["longitude"].values, forest["latitude"].values, YEARS_PRE
        )
        df = forest.merge(df_sat, on=["longitude", "latitude"], how="inner")
    else:
        df_sat = pd.read_csv(CLIM_FP)
        df = pd.merge(df_sat, veg_class, on=["latitude", "longitude"], how="inner")
    df = df[df["veg_class"].isin([11, 12, 13, 14])]

    eos_cols = [c for c in df.columns if "eos" in c]
    sos_cols = [c for c in df.columns if "sos" in c]
    years = [str(y) for y in YEARS_PRE]
    df = df.drop(columns=eos_cols + sos_cols, errors="ignore")
    df = load_gimms_snowfilter_sos_eos(df, YEARS_PRE)
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    sos_cols = [c for c in df.columns if c.startswith("sos_")]
    t_cols = [c for c in df.columns if "annual_t" in c]
    p_cols = [c for c in df.columns if "annual_p" in c]

    df = df[[c for c in eos_cols + t_cols + p_cols + sos_cols if any(y in c for y in years)]
            + ["latitude", "longitude", "veg_class"]].copy()
    t_cols_df = [c for c in df.columns if "annual_t" in c]
    df[t_cols_df] = df[t_cols_df] - 273.5  # K -> C
    df.columns = df.columns.str.replace(r"\D*(\d{4})$", lambda m: f"{m.group(0)[0:-4]}{m.group(1)}", regex=True)
    df["annual_t"] = df[[c for c in df.columns if "annual_t" in c]].mean(axis=1)
    df["annual_p"] = df[[c for c in df.columns if "annual_p" in c]].mean(axis=1)
    eos_year_cols = [c for c in df.columns if c.startswith("eos_")]
    df["eos"] = df[eos_year_cols].mean(axis=1)
    df = df[df["eos"].notna()].copy()
    return df


def attach_cached_preseason(df):
    """Attach the cached selected preseason T and P series to each pixel-year."""
    zs = np.load(FP_PRESEASON_SELECTED)
    ok = (
        [int(y) for y in zs["years"].tolist()] == YEARS_PRE
        and len(zs["latitude"]) == len(df)
        and np.allclose(zs["latitude"], df["latitude"].values, atol=1e-6, rtol=0)
        and np.allclose(zs["longitude"], df["longitude"].values, atol=1e-6, rtol=0)
        and zs["t_sel"].shape == (len(df), len(YEARS_PRE))
        and zs["p_sel"].shape == (len(df), len(YEARS_PRE))
    )
    if not ok:
        raise RuntimeError(
            "Cached selected preseason T/P does not match the pixel table "
            f"({FP_PRESEASON_SELECTED}); the preseason cache is missing."
        )
    print("Using cached selected preseason T/P:", FP_PRESEASON_SELECTED)
    t_sel, p_sel = zs["t_sel"], zs["p_sel"]
    new = {}
    for yi, year in enumerate(YEARS_PRE):
        new[f"preseason_t_{year}"] = t_sel[:, yi]
        new[f"preseason_p_{year}"] = p_sel[:, yi]
    new["preseason_t_months"] = zs["L_t"]
    new["preseason_p_months"] = zs["L_p"]
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def load_data():
    df = read_satellite_data_gimms()
    return attach_cached_preseason(df)


# ----------------------------------------------------------------------------
# Anomalies
# ----------------------------------------------------------------------------
def cal_anomalies(df):
    df = df.copy()
    eos_cols = sorted([c for c in df.columns if re.fullmatch(r"eos_\d{4}", c)],
                      key=lambda c: c.split("_")[1])
    t_cols = sorted([c for c in df.columns if re.fullmatch(r"preseason_t_\d{4}", c)],
                    key=lambda c: c.split("_")[2])
    p_cols = sorted([c for c in df.columns if re.fullmatch(r"preseason_p_\d{4}", c)],
                    key=lambda c: c.split("_")[2])

    df["eos"] = df[eos_cols].mean(axis=1, skipna=True)
    df["preseason_t"] = df[t_cols].mean(axis=1, skipna=True)
    df["preseason_p"] = df[p_cols].mean(axis=1, skipna=True)

    eos_anom = df[eos_cols].sub(df["eos"], axis=0)
    eos_anom.columns = [f"eos_anom_{c.split('_')[1]}" for c in eos_cols]
    t_anom = df[t_cols].sub(df["preseason_t"], axis=0)
    t_anom.columns = [f"preseason_t_anom_{c.split('_')[2]}" for c in t_cols]
    # preseason_p stored in metres (window sum); anomaly in mm
    p_anom = df[p_cols].sub(df["preseason_p"], axis=0) * 1000
    p_anom.columns = [f"preseason_p_anom_{c.split('_')[2]}" for c in p_cols]
    return pd.concat([df, eos_anom, t_anom, p_anom], axis=1)


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def anomaly_grid(df, t_bins=T_BINS, p_bins=P_BINS, trim=True, lower=5, upper=95, min_count=10):
    eos_anom = df[[c for c in df.columns if c.startswith("eos_anom_")]].to_numpy().ravel()
    t_anom = df[[c for c in df.columns if c.startswith("preseason_t_anom_")]].to_numpy().ravel()
    p_anom = df[[c for c in df.columns if c.startswith("preseason_p_anom_")]].to_numpy().ravel()

    mask = ~np.isnan(eos_anom) & ~np.isnan(t_anom) & ~np.isnan(p_anom)
    eos_anom, t_anom, p_anom = eos_anom[mask], t_anom[mask], p_anom[mask]
    if trim and len(eos_anom):
        e_low, e_high = np.percentile(eos_anom, [lower, upper])
        mask = (eos_anom >= e_low) & (eos_anom <= e_high)
        eos_anom, t_anom, p_anom = eos_anom[mask], t_anom[mask], p_anom[mask]

    stat, x_edge, y_edge, _ = binned_statistic_2d(
        t_anom, p_anom, eos_anom, statistic="mean", bins=[t_bins, p_bins])
    count, _, _, _ = binned_statistic_2d(
        t_anom, p_anom, eos_anom, statistic="count", bins=[t_bins, p_bins])
    stat = stat.copy()
    stat[count < min_count] = np.nan

    t_centers = (x_edge[:-1] + x_edge[1:]) / 2
    p_centers = (y_edge[:-1] + y_edge[1:]) / 2
    T, P = np.meshgrid(t_centers, p_centers, indexing="ij")
    quads = {
        "T>0, P>0": (T > 0) & (P > 0),
        "T>0, P<0": (T > 0) & (P < 0),
        "T<0, P>0": (T < 0) & (P > 0),
        "T<0, P<0": (T < 0) & (P < 0),
    }
    pct = {}
    for label, q in quads.items():
        vals = stat[q]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            pct[label] = (0.0, 0.0)
        else:
            pct[label] = (100.0 * np.mean(vals > 0), 100.0 * np.mean(vals < 0))
    return stat, x_edge, y_edge, pct, len(eos_anom)


def draw_anomaly_panel(ax, df_anom):
    stat, x_edge, y_edge, pct, n = anomaly_grid(df_anom)
    pcm = ax.pcolormesh(x_edge, y_edge, stat.T, cmap=CMAP, norm=NORM, shading="auto",
                        zorder=0, rasterized=True)
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-400, 400)
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax.tick_params(labelsize=FS_TICK)

    text_positions = {
        "T>0, P>0": (0.93, 0.90),
        "T>0, P<0": (0.93, 0.10),
        "T<0, P>0": (0.07, 0.90),
        "T<0, P<0": (0.07, 0.10),
    }
    for label, (x_pos, y_pos) in text_positions.items():
        pos_pct, neg_pct = pct[label]
        ax.add_patch(Rectangle((x_pos - 0.11, y_pos - 0.07), 0.15, 0.15,
                               transform=ax.transAxes, color="white", zorder=1))
        ax.text(x_pos, y_pos + 0.01, f"{pos_pct:.1f}%", transform=ax.transAxes,
                fontsize=FS_PCT, ha="center", va="bottom", color=BAR_COLORS["Positive"],
                fontweight="bold", zorder=2)
        ax.text(x_pos, y_pos - 0.03, f"{neg_pct:.1f}%", transform=ax.transAxes,
                fontsize=FS_PCT, ha="center", va="top", color=BAR_COLORS["Negative"],
                fontweight="bold", zorder=2)
    return pcm, pct, n


# ----------------------------------------------------------------------------
# Assemble
# ----------------------------------------------------------------------------
def region_frames(df):
    """Split into cold-dry, hot-dry and wet regions (annual_p in m/year)."""
    return {
        "all": cal_anomalies(df),
        "cold-dry": cal_anomalies(df[(df["annual_t"] < MAT_SPLIT) & (df["annual_p"] < P_WET)].copy()),
        "hot-dry": cal_anomalies(df[(df["annual_t"] > MAT_SPLIT) & (df["annual_p"] < P_WET)].copy()),
        "wet": cal_anomalies(df[(df["annual_p"] >= P_WET)].copy()),
    }


PANELS = [("all", "All regions"), ("cold-dry", "Cold-dry regions"),
          ("hot-dry", "Hot-dry regions"), ("wet", "Wet regions")]


def make_figure(df):
    frames = region_frames(df)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.2, wspace=0.12, hspace=0.24)

    pcm = None
    for ax, letter, (key, title) in zip(axes.flat, "abcd", PANELS):
        pcm, pct, n = draw_anomaly_panel(ax, frames[key])
        print(f"{key:9s} pixels={len(frames[key]):6d} samples={n:8d} "
              + "  ".join(f"{q}: +{p:.1f}/-{m:.1f}" for q, (p, m) in pct.items()))
        ax.text(0.0, 1.03, letter, transform=ax.transAxes, fontsize=FS_PANEL,
                fontweight="bold", va="bottom", ha="left")
        ax.text(0.05, 1.03, title, transform=ax.transAxes, fontsize=FS_TITLE,
                va="bottom", ha="left")
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

    for ax in axes[:, 0]:
        ax.set_ylabel("Preseason P anomaly (mm/year)", fontsize=FS_LABEL)
    for ax in axes[1, :]:
        ax.set_xlabel("Preseason T anomaly (°C)", fontsize=FS_LABEL)

    cax = fig.add_axes([0.36, 0.085, 0.32, 0.022])
    cbar = fig.colorbar(pcm, cax=cax, orientation="horizontal")
    cbar.set_ticks([-4, -3, -2, -1, 0, 1, 2, 3, 4])
    cbar.ax.tick_params(labelsize=FS_TICK)
    cbar.set_label("EOS anomaly (days)", fontsize=FS_LABEL)
    cbar.outline.set_linewidth(0.8)
    return fig


def main():
    df = load_data()
    print("Forest pixels:", len(df))
    fig = make_figure(df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp)


if __name__ == "__main__":
    main()
