#!/usr/bin/env python3
"""Figure 1: EOS across mean annual temperature (MAT) and precipitation (MAP)."""
import argparse
import glob
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import f as f_dist
from scipy.stats import linregress

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ed_si"))
from _pep_common import draw_pep_trend  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw"
OUT_DIR = ROOT / "figures/main"
OUT_STEM = "Fig1"

FS_LABEL = 12
FS_TICK = 10
FS_ANNOT = 10
FS_PANEL = 16

DRY_C = "#e03c31"
FIT_C = "#e4542a"
EOS_CMAP = LinearSegmentedColormap.from_list(
    "custom_cmap",
    ["#0b3c68", "#165188", "#2066a8", "#4d91c4", "#8ec1da",
     "#fbebe1", "#f6d6c2", "#d47264", "#c14d48", "#ae282c"],
)

# Panel a constants
SATELLITE = "gimms"
P_THRESH = 1000            # mm/yr
T_BREAK_DEFAULT = 7.25
DLIM = (-6.5, 12)
WLIM = (-4.5, 20)
POS1 = (0.1, 0.5)          # R2 text position (axes fraction), before turning point
POS2 = (0.7, 0.2)          # after turning point
X_DISPLAY = (-7, 20)
Y_DISPLAY = (200, 1750)
VLIM = (250, 320)
MIN_Z_COUNT = 10
MIN_SEG = 20


# ============================================================================
# Panel a: data
# ============================================================================
GIMMS_PHENOLOGY_DIR = DATA / "satellite_data/images/PKU-GIMMS/phenology"
GIMMS_PHENOLOGY_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"


def load_gimms_snowfilter_sos_eos(df, years):
    coords = list(zip(df["longitude"].values, df["latitude"].values))
    n = len(coords)
    sample_year = next(y for y in years
                       if (GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=y)).exists())
    with rasterio.open(GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=sample_year)) as src:
        transform = src.transform
        height, width = src.height, src.width
    rows, cols = rasterio.transform.rowcol(transform, df["longitude"].values, df["latitude"].values)
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    valid_rc = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)

    new = {}
    for year in years:
        fp = GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=year)
        if not fp.exists():
            print(f"  missing phenology file: {fp}", flush=True)
            new[f"sos_{year}"] = np.full(n, np.nan)
            new[f"eos_{year}"] = np.full(n, np.nan)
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
        new[f"sos_{year}"] = sos
        new[f"eos_{year}"] = eos
    df = df.copy()
    for year in years:  # column order: sos_y, eos_y, ...
        df[f"sos_{year}"] = new[f"sos_{year}"]
        df[f"eos_{year}"] = new[f"eos_{year}"]
    return df


def _load_annual_climate_for_coords(lons, lats, years):
    """Annual T and P for the given coordinates (matched on coordinates rounded to 5 decimals, first match)."""
    years = set(int(y) for y in years)
    coords = pd.DataFrame({"longitude": lons, "latitude": lats})
    coords["_lo"] = np.round(coords["longitude"], 5)
    coords["_la"] = np.round(coords["latitude"], 5)
    keys = coords[["_lo", "_la"]].drop_duplicates()

    def load_chunked(paths, prefix):
        hits = []
        for fp in paths:
            cols = pd.read_csv(fp, nrows=0).columns
            ycols = [c for c in cols if c.startswith(prefix) and int(c.split("_")[-1]) in years]
            if not ycols:
                continue
            for chunk in pd.read_csv(fp, usecols=["longitude", "latitude"] + ycols, chunksize=500_000):
                chunk["_lo"] = np.round(chunk["longitude"], 5)
                chunk["_la"] = np.round(chunk["latitude"], 5)
                sub = chunk.merge(keys, on=["_lo", "_la"], how="inner")
                if len(sub):
                    hits.append(sub)
        df = pd.concat(hits, ignore_index=True)
        ycols = [c for c in df.columns if c.startswith(prefix)]
        df = df.groupby(["_lo", "_la"], as_index=False, sort=False)[ycols].first()
        return coords[["_lo", "_la"]].merge(df, on=["_lo", "_la"], how="left")

    cdir = DATA / "climate_data/tables/climate_data"
    print("  loading annual T from climate tables...", flush=True)
    tdf = load_chunked([cdir / "temp/temp-1982-1999.csv", cdir / "temp/temp-2000-2024.csv"], "annual_t_")
    print("  loading annual P from climate tables...", flush=True)
    pdf = load_chunked([cdir / "prcp/prcp-1982-1999.csv", cdir / "prcp/prcp-2000-2024.csv"], "annual_p_")
    out = coords[["longitude", "latitude"]].copy()
    for c in tdf.columns:
        if c.startswith("annual_t_"):
            out[c] = tdf[c].values
    for c in pdf.columns:
        if c.startswith("annual_p_"):
            out[c] = pdf[c].values
    return out


def read_satellite_data_gimms(veg_type=0):
    veg_class = pd.read_csv(DATA / "veg_class_data/tables/veg_class.csv")
    clim_fp = DATA / "satellite_data/tables/phenology_climate/gimms.csv"
    years = list(range(1982, 2023))
    if not clim_fp.exists():
        print(f"  {clim_fp} missing - rebuilding annual T/P from climate tables", flush=True)
        forest = veg_class[veg_class["veg_class"].isin([12, 13, 14])].copy()
        df_satellite = _load_annual_climate_for_coords(forest["longitude"].values,
                                                       forest["latitude"].values, years)
        df = forest.merge(df_satellite, on=["longitude", "latitude"], how="inner")
    else:
        df_satellite = pd.read_csv(clim_fp)
        df = pd.merge(df_satellite, veg_class, on=["latitude", "longitude"], how="inner")
    df = df[df["veg_class"].isin([12, 13, 14])]

    eos_cols = [c for c in df.columns if "eos" in c]
    sos_cols = [c for c in df.columns if "sos" in c]
    df = df.drop(columns=eos_cols + sos_cols, errors="ignore")
    df = load_gimms_snowfilter_sos_eos(df, years)
    t_cols = [c for c in df.columns if "annual_t" in c]
    p_cols = [c for c in df.columns if "annual_p" in c]
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    sos_cols = [c for c in df.columns if c.startswith("sos_")]
    ys = [str(y) for y in years]
    df = df[[c for c in eos_cols + t_cols + p_cols + sos_cols if any(y in c for y in ys)]
            + ["latitude", "longitude", "veg_class"]].copy()
    t_cols_df = [c for c in df.columns if "annual_t" in c]
    df[t_cols_df] = df[t_cols_df] - 273.5  # K -> C
    df["annual_t"] = df[[c for c in df.columns if "annual_t" in c]].mean(axis=1)
    df["annual_p"] = df[[c for c in df.columns if "annual_p" in c]].mean(axis=1)
    df["eos"] = df[[c for c in df.columns if c.startswith("eos_")]].mean(axis=1)
    df = df[df["eos"].notna()].copy()
    return df


def load_panel_a(cache_dir):
    fp = cache_dir / "fig1a_gimms_xyz.csv" if cache_dir else None
    if fp is not None and fp.exists():
        d = pd.read_csv(fp)
        print("  panel a: loaded cache", fp)
        return d["annual_t"].to_numpy(), d["annual_p"].to_numpy(), d["eos"].to_numpy()
    df = read_satellite_data_gimms(0)
    df = df[(df["annual_t"] >= -20) & (df["annual_t"] <= 20) &
            (df["annual_p"] >= 0) & (df["annual_p"] <= 4)]
    if fp is not None:
        df[["annual_t", "annual_p", "eos"]].to_csv(fp, index=False)
    return df["annual_t"].to_numpy(), df["annual_p"].to_numpy(), df["eos"].to_numpy()


# ============================================================================
# Panel a: statistics
# ============================================================================
def filter_extremes(x_all, p_all, z_all):
    y_all = p_all * 1000
    x_low, x_high = np.nanpercentile(x_all, [0, 100])
    y_low, y_high = np.nanpercentile(y_all, [0, 100])
    mask = (x_all >= x_low) & (x_all <= x_high) & (y_all >= y_low) & (y_all <= y_high)
    return x_all[mask], y_all[mask], z_all[mask]


def compute_binned_means(x, y, z, min_z_count):
    x_bins = np.arange(-7, 20.5, 0.5)
    y_bins = np.arange(300, 1850, 100)
    z_mean = np.full((len(x_bins) - 1, len(y_bins) - 1), np.nan)
    for i in range(len(x_bins) - 1):
        mx = (x >= x_bins[i]) & (x < x_bins[i + 1])
        for j in range(len(y_bins) - 1):
            mask = mx & (y >= y_bins[j]) & (y < y_bins[j + 1])
            if np.sum(mask) >= min_z_count:
                z_mean[i, j] = np.nanmean(z[mask])
    x_step = x_bins[1] - x_bins[0]
    y_step = y_bins[1] - y_bins[0]
    x_edges = np.concatenate([[x_bins[0] - x_step / 2], x_bins + x_step / 2])
    y_edges = np.concatenate([[y_bins[0] - y_step / 2], y_bins + y_step / 2])
    return z_mean, (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2


def bin_to_half_degree(vals):
    return np.floor(vals * 2) / 2 + 0.25


def _piecewise_sse(xs, zs, bp):
    left, right = xs <= bp, xs >= bp
    s1, i1, *_ = linregress(xs[left], zs[left])
    s2, i2, *_ = linregress(xs[right], zs[right])
    pred = np.empty_like(zs)
    pred[left] = s1 * xs[left] + i1
    pred[right] = s2 * xs[right] + i2
    both = left & right
    if both.any():
        pred[both] = 0.5 * ((s1 * xs[both] + i1) + (s2 * xs[both] + i2))
    return np.sum((zs - pred) ** 2)


def _search_breakpoint(xs, zs, candidates):
    best_sse, best_bp = np.inf, np.nan
    for bp in candidates:
        if (xs <= bp).sum() < MIN_SEG or (xs >= bp).sum() < MIN_SEG:
            continue
        sse = _piecewise_sse(xs, zs, bp)
        if sse < best_sse:
            best_sse, best_bp = sse, float(bp)
    return best_bp


def _breakpoint_significant(xs, zs, bp):
    if np.isnan(bp):
        return False
    sse_p = _piecewise_sse(xs, zs, bp)
    s_s, i_s, *_ = linregress(xs, zs)
    sse_s = np.sum((zs - (s_s * xs + i_s)) ** 2)
    df2 = len(xs) - 4
    if df2 <= 0:
        return False
    F = ((sse_s - sse_p) / 2) / (sse_p / df2)
    p_val = 1 - f_dist.cdf(F, 2, df2)
    return bool(p_val < 0.05 and (sse_s - sse_p) / sse_s >= 0.015)


def breakpoint_from_raw_grids(x, y, z, dry):
    """Dry- and wet-region breakpoints used for the heat-map lines."""
    lim1, lim2 = DLIM if dry else WLIM
    sel = (y < P_THRESH) if dry else (y >= P_THRESH)
    sel = sel & np.isfinite(x) & np.isfinite(z) & (x >= lim1) & (x <= lim2)
    xs, zs = np.asarray(x[sel], float), np.asarray(z[sel], float)
    xb = bin_to_half_degree(xs)
    mids = np.unique(np.sort(xb))
    means = np.array([np.nanmean(zs[xb == m]) for m in mids])
    if len(mids) == 0:
        return np.nan
    peak = float(mids[int(np.nanargmax(means))])
    bp = _search_breakpoint(xs, zs, mids[mids >= peak])
    return bp if _breakpoint_significant(xs, zs, bp) else np.nan


def bottom_stats(x, y, z):
    """Binned EOS series, turning point and piecewise fits for the lower part of panel a."""
    low_mask, high_mask = y < P_THRESH, y >= P_THRESH
    x_binned = bin_to_half_degree(x)
    bin_mids = np.unique(np.sort(x_binned))

    def binned_stats(x_vals, z_vals, x_min, x_max):
        means, stds, mids = [], [], []
        for xm in bin_mids:
            if xm < x_min or xm > x_max:
                continue
            mask = x_vals == xm
            if np.any(mask):
                means.append(np.nanmean(z_vals[mask]))
                stds.append(np.nanstd(z_vals[mask]))
                mids.append(xm)
        return np.array(mids), np.array(means), np.array(stds)

    low = binned_stats(x_binned[low_mask], z[low_mask], *DLIM)
    high = binned_stats(x_binned[high_mask], z[high_mask], *WLIM)

    def turning_point(series, mask, lims):
        mids, mean, _ = series
        peak = np.nan
        if len(mids) and np.any(np.isfinite(mean)):
            peak = float(mids[int(np.nanargmax(mean))])
        xs, zs = x[mask], z[mask]
        ok = np.isfinite(xs) & np.isfinite(zs) & (xs >= lims[0]) & (xs <= lims[1])
        xs, zs = xs[ok], zs[ok]
        cands = mids[np.isfinite(mids) & (mids >= peak)] if np.isfinite(peak) else mids
        bp = _search_breakpoint(xs, zs, cands)
        return bp, _breakpoint_significant(xs, zs, bp)

    bp_dry, dry_has_bp = turning_point(low, low_mask, DLIM)
    bp_wet, wet_has_bp = turning_point(high, high_mask, WLIM)
    print(f"  panel a: dry turning point = {bp_dry} (significant: {dry_has_bp}); "
          f"wet = {bp_wet} (significant: {wet_has_bp})")

    fits = []  # (x_fit, y_fit, r2, p, text_pos)
    mids_low, z_low_mean, _ = low
    valid = np.isfinite(mids_low) & np.isfinite(z_low_mean)
    xv, zv = mids_low[valid], z_low_mean[valid]
    if not np.isnan(bp_dry) and dry_has_bp:
        for m, pos in ((xv <= bp_dry, POS1), (xv >= bp_dry, POS2)):
            if np.sum(m) >= 2:
                s, i, r, p, _ = linregress(xv[m], zv[m])
                xf = np.linspace(xv[m].min(), xv[m].max(), 100)
                fits.append((xf, s * xf + i, r ** 2, p, pos))
    else:
        s, i, r, p, _ = linregress(xv, zv)
        xf = np.linspace(xv.min(), xv.max(), 100)
        fits.append((xf, s * xf + i, r ** 2, p, POS1))
        bp_dry = np.nan
    return low, high, bp_dry, fits


def format_p(p):
    if p < 0.01:
        return "p<0.01"
    if p < 0.05:
        return "p<0.05"
    return f"p={p:.2f}"


# ============================================================================
# Panel a: drawing
# ============================================================================
def draw_heatmap(ax, z_mean, x_bins, y_bins, norm, t_break):
    x_step = x_bins[1] - x_bins[0]
    y_step = y_bins[1] - y_bins[0]
    x_edges = np.concatenate([[x_bins[0] - x_step / 2], x_bins + x_step / 2])
    y_edges = np.concatenate([[y_bins[0] - y_step / 2], y_bins + y_step / 2])
    ax.imshow(z_mean.T, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
              cmap=EOS_CMAP, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xlim(*X_DISPLAY)
    ax.set_ylim(*Y_DISPLAY)
    ax.set_yticks([400, 800, 1200, 1600])
    ax.set_ylabel("MAP (mm/year)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK, labelbottom=False)

    t_break = t_break if np.isfinite(t_break) else T_BREAK_DEFAULT
    ax.axhline(y=P_THRESH, color="black", linestyle="--", linewidth=1.0)
    ax.vlines(x=t_break, ymin=ax.get_ylim()[0], ymax=P_THRESH, colors="black",
              linestyles="--", linewidth=1.0)
    kw = dict(fontsize=FS_ANNOT, color="black")
    ax.text(X_DISPLAY[0] + 0.5, Y_DISPLAY[1] - 50, "Wet regions", ha="left", va="top", **kw)
    ax.text(X_DISPLAY[0] + 0.5, Y_DISPLAY[0] + 50, "Cold-dry regions", ha="left", va="bottom", **kw)
    ax.text(X_DISPLAY[1] - 0.5, Y_DISPLAY[0] + 50, "Hot-dry regions", ha="right", va="bottom", **kw)


def draw_eos_vs_mat(ax, low, high, bp_dry, fits):
    mids_low, z_low_mean, z_low_std = low
    mids_high, z_high_mean, z_high_std = high
    ax.fill_between(mids_high, z_high_mean - z_high_std, z_high_mean + z_high_std,
                    color="gray", alpha=0.15, zorder=1, lw=0)
    ax.plot(mids_high, z_high_mean, color="gray", lw=2, alpha=0.6, zorder=1)
    ax.fill_between(mids_low, z_low_mean - z_low_std, z_low_mean + z_low_std,
                    color=DRY_C, alpha=0.15, zorder=2, lw=0)
    ax.plot(mids_low, z_low_mean, color=DRY_C, lw=2, alpha=0.6, zorder=3)

    for xf, yf, r2, p, pos in fits:
        ax.plot(xf, yf, linestyle="--", color=FIT_C, linewidth=2.5, zorder=4)
        ax.text(pos[0], pos[1], f"R²={r2:.2f}, {format_p(p)}", transform=ax.transAxes,
                fontsize=FS_ANNOT, color=DRY_C, ha="left", va="bottom", zorder=5)
        print(f"  panel a fit: R2={r2:.3f}, p={p:.3g}")
    if np.isfinite(bp_dry):
        ax.axvline(bp_dry, color=FIT_C, linestyle="-", linewidth=2, alpha=0.5, zorder=4)
        ax.text(bp_dry + 2, ax.get_ylim()[1] - 5, f"{bp_dry:.2f}°C", color=FIT_C,
                fontsize=FS_ANNOT, ha="center", va="top", weight="bold", zorder=5)

    handles = [Line2D([0], [0], color="gray", lw=7, label="Wet regions"),
               Line2D([0], [0], color=DRY_C, lw=7, label="Dry regions")]
    ax.legend(handles=handles, fontsize=FS_ANNOT, frameon=False, loc="upper left",
              handlelength=1.0, handleheight=0.8)
    ax.set_xlim(*X_DISPLAY)
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)


def draw_colorbar(fig, cax, norm):
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=EOS_CMAP), cax=cax, extend="neither")
    cbar.set_ticks(np.arange(VLIM[0] + 10, VLIM[1], 10).tolist())
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    cbar.ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)


# ============================================================================
# Panel b: PEP725 all species
# ============================================================================
PEP_LOW, PEP_HIGH = "Dry regions", "Wet regions"
PEP_PALETTE = {PEP_LOW: DRY_C, PEP_HIGH: "gray"}
PEP_TEMP_MIN, PEP_TEMP_MAX = 5.0, 12.0
X_START = 8.0  # first MAT bin shown on the x axis (°C)
PEP_P_THRESHOLD = 1.0


def load_panel_b(cache_dir):
    fp = cache_dir / "fig1b_pep725_trimmed.csv" if cache_dir else None
    bin_edges = np.arange(PEP_TEMP_MIN, PEP_TEMP_MAX + 0.5, 0.5)
    bin_labels = [f"{bin_edges[i]:.1f}" for i in range(len(bin_edges) - 1)]
    if fp is not None and fp.exists():
        d = pd.read_csv(fp, dtype={"Temp_Bin": str})
        d["Temp_Bin"] = pd.Categorical(d["Temp_Bin"], categories=bin_labels, ordered=True)
        print("  panel b: loaded cache", fp)
        return d

    raw = pd.read_csv(DATA / "pep725_data/tables/pep725_revised_06052026.csv")
    raw = raw[raw["species"] != "Fagus"].copy()
    print("  panel b species:", sorted(raw["species"].unique()))
    eos_cols = [c for c in raw.columns if c.startswith("eos_") and c != "eos_code"]
    temp_cols = [c for c in raw.columns if c.startswith("annual_t_")]
    precip_cols = [c for c in raw.columns if c.startswith("annual_p_")]

    df_eos = raw.melt(id_vars=["PEP_ID", "species", "latitude"], value_vars=eos_cols,
                      var_name="Year", value_name="EOS")
    df_eos["Year"] = df_eos["Year"].str.replace("eos_", "").astype(int)
    df_temp = raw.melt(id_vars=["PEP_ID", "species"], value_vars=temp_cols,
                       var_name="Year", value_name="Annual_Temp")
    df_temp["Year"] = df_temp["Year"].str.replace("annual_t_", "").astype(int)
    df_precip = raw.melt(id_vars=["PEP_ID", "species"], value_vars=precip_cols,
                         var_name="Year", value_name="Annual_Precip")
    df_precip["Year"] = df_precip["Year"].str.replace("annual_p_", "").astype(int)

    merged = pd.merge(df_eos, df_temp, on=["PEP_ID", "species", "Year"])
    merged = pd.merge(merged, df_precip, on=["PEP_ID", "species", "Year"])
    merged = merged.dropna(subset=["EOS", "Annual_Temp", "Annual_Precip"])
    if merged["Annual_Temp"].mean() > 200:
        merged["Annual_Temp"] = merged["Annual_Temp"] - 273.15

    d = (merged.groupby(["PEP_ID", "species"])
         .agg({"EOS": "mean", "Annual_Temp": "mean", "Annual_Precip": "mean"})
         .reset_index()
         .rename(columns={"EOS": "mean_EOS", "Annual_Temp": "mean_Temp",
                          "Annual_Precip": "mean_Precip"}))
    d = d[(d["mean_Temp"] >= PEP_TEMP_MIN) & (d["mean_Temp"] <= PEP_TEMP_MAX)].copy()
    d["Temp_Bin"] = pd.cut(d["mean_Temp"], bins=bin_edges, labels=bin_labels, include_lowest=True)
    d = d.dropna(subset=["Temp_Bin"])
    d["Precip_Group"] = np.where(d["mean_Precip"] <= PEP_P_THRESHOLD, PEP_LOW, PEP_HIGH)

    chunks = []
    for _, g in d.groupby(["Precip_Group", "Temp_Bin"], observed=False):
        chunks.append(g if len(g) >= 10 else g.iloc[0:0])
    trimmed = pd.concat(chunks, ignore_index=True)
    print(f"  panel b: sites={trimmed['PEP_ID'].nunique()}, site-species={len(trimmed)}")
    if fp is not None:
        trimmed.to_csv(fp, index=False)
    return trimmed


def draw_pep725(ax, data):
    draw_pep_trend(ax, data, DRY_C, x_start=X_START, fs_label=FS_LABEL, fs_tick=FS_TICK, fs_annot=FS_ANNOT,
                   err="sd", ms=10, mew=0, offset=0.07, ylim=(265, 320), ystep=10)


# ============================================================================
# Panel c: SPRUCE
# ============================================================================
TEMP_MAPPING = {2: "Ambient", 4: "+4.5", 5: "Ambient", 6: "Control", 7: "Ambient", 8: "+6.75",
                9: "Ambient", 10: "+9", 11: "+2.25", 13: "+4.5", 14: "Ambient", 15: "Ambient",
                16: "+6.75", 17: "+9", 19: "Control", 20: "+2.25", 21: "Ambient"}
TEMP_NUMERIC = {"Control": 0, "+2.25": 2.25, "+4.5": 4.5, "+6.75": 6.75, "+9": 9}
SPRUCE_COLORS = ["#8ec1da", "#cde1ec", "#ededed", "#f6d6c2", "#d47264"]


def load_spruce_envir(cache_dir):
    fp = cache_dir / "fig1c_spruce_envir.csv" if cache_dir else None
    if fp is not None and fp.exists():
        print("  panel c: loaded cache", fp)
        return pd.read_csv(fp)
    base_dir = DATA / "spruce_data/WEW_Complete_Environ_20240328"
    dfs = []
    for file_path in glob.glob(os.path.join(base_dir, "*Complete_Environ_20240328.csv")):
        d = pd.read_csv(file_path, comment="#",
                        usecols=["TIMESTAMP", "TA_2_0__1", "Plot", "Temp_target", "CO2_trmt"])
        dfs.append(d[["TIMESTAMP", "TA_2_0__1", "Plot", "Temp_target", "CO2_trmt"]])
    data = pd.concat(dfs, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data["TIMESTAMP"].str.strip(), errors="coerce")
    mask = data["timestamp"].isna()
    if mask.any():
        extracted = data.loc[mask, "TIMESTAMP"].str.strip().str.extract(
            r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", expand=False)
        data.loc[mask, "timestamp"] = pd.to_datetime(extracted, errors="coerce")
    data["year"] = data["timestamp"].dt.year
    clean = data.dropna(subset=["timestamp", "TA_2_0__1"])
    annual = clean.groupby(["year", "Plot"])["TA_2_0__1"].mean().reset_index()
    pivot = annual.pivot(index="Plot", columns="year", values="TA_2_0__1")
    pivot.columns = [f"annual_temp_{int(y)}" for y in pivot.columns]
    envir = pivot.reset_index().rename(columns={"Plot": "plot"})
    if fp is not None:
        envir.to_csv(fp, index=False)
    return envir


def load_panel_c(cache_dir):
    df_envir = load_spruce_envir(cache_dir)
    df = pd.read_csv(DATA / "spruce_data/ORNL_PhenoCam/Phenology_TransitionDates_3day_2015_2023.csv")
    sos = df[df["direction"] == "rising"].pivot_table(index=["veg_type", "plot"], columns="year",
                                                      values="transition_doy")
    sos.columns = ["sos_" + str(c) for c in sos.columns]
    eos = df[df["direction"] == "falling"].pivot_table(index=["veg_type", "plot"], columns="year",
                                                       values="transition_doy")
    eos.columns = ["eos_" + str(c) for c in eos.columns]
    pheno = pd.merge(sos.reset_index(), eos.reset_index(), on=["veg_type", "plot"], how="outer")
    pheno = pheno.merge(df_envir, on="plot", how="inner")
    pheno["co2_level"] = np.where(pheno["plot"].isin([4, 10, 11, 16, 19]), "elevated", "ambient")
    pheno = pheno[pheno["co2_level"] == "ambient"]
    pheno = pheno.drop(columns=["eos_2015"], errors="ignore")
    pheno["Temperature"] = pheno["plot"].map(TEMP_MAPPING)
    pheno["Temp_numeric"] = pheno["Temperature"].map(TEMP_NUMERIC)
    eos_cols = [c for c in pheno.columns if c.startswith("eos_")]
    long = pheno.melt(id_vars=["plot", "Temp_numeric"], value_vars=eos_cols,
                      var_name="Year", value_name="EOS").dropna()
    groups = long.groupby("Temp_numeric")["EOS"].apply(list).reset_index()
    print(f"  panel c: n obs = {sum(len(v) for v in groups['EOS'])}")
    return groups


def draw_spruce(ax, groups):
    data = groups["EOS"].tolist()
    positions = list(range(len(groups)))
    means = groups["EOS"].apply(np.mean)
    bp = ax.boxplot(data, positions=positions, patch_artist=True,
                    medianprops=dict(color="black"), capprops=dict(visible=False),
                    showfliers=False, widths=0.5)
    for patch, color in zip(bp["boxes"], SPRUCE_COLORS):
        patch.set_facecolor(color)
    ax.scatter(positions, means, color="black", marker="x", s=60, zorder=5)
    for i, mean in enumerate(means):
        xy = bp["whiskers"][2 * i].get_xydata()
        ax.text(xy[0, 0], np.min(xy[:, 1]) - 0.5, f"{mean:.0f}", color="black",
                ha="center", va="top", fontsize=FS_ANNOT)
    print("  panel c means:", [round(m, 1) for m in means])
    ax.set_xticks(positions)
    ax.set_xticklabels([f"+{t}" for t in groups["Temp_numeric"]])
    ax.set_xlabel("Temperature Treatment (°C)", fontsize=FS_LABEL)
    ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)
    ax.set_ylim(270, 340)
    ax.set_yticks([280, 300, 320, 340])
    ax.tick_params(labelsize=FS_TICK)


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("Panel a (GIMMS)...", flush=True)
    xa, pa, za = load_panel_a(args.cache_dir)
    x, y, z = filter_extremes(xa, pa, za)
    print(f"  panel a pixels: {len(x)}")
    z_mean, x_bins, y_bins = compute_binned_means(x, y, z, MIN_Z_COUNT)
    t_break_map = breakpoint_from_raw_grids(x, y, z, dry=True)
    low, high, bp_dry, fits = bottom_stats(x, y, z)
    print(f"  ({time.time() - t0:.0f}s)")

    print("Panel b (PEP725)...", flush=True)
    pep = load_panel_b(args.cache_dir)
    print(f"  ({time.time() - t0:.0f}s)")
    print("Panel c (SPRUCE)...", flush=True)
    spruce = load_panel_c(args.cache_dir)
    print(f"  ({time.time() - t0:.0f}s)")

    fig = plt.figure(figsize=(13, 6.6))
    outer = GridSpec(1, 4, figure=fig, width_ratios=[1.0, 0.035, 0.26, 0.82], wspace=0.04,
                     left=0.06, right=0.99, top=0.96, bottom=0.09)
    gl = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.25, 1.0], hspace=0.12)
    gc = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], height_ratios=[0.3, 1.0, 0.3])
    gr = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[3], height_ratios=[1.15, 1.0], hspace=0.38)

    ax_map = fig.add_subplot(gl[0])
    ax_line = fig.add_subplot(gl[1], sharex=ax_map)
    cax = fig.add_subplot(gc[1])
    ax_b = fig.add_subplot(gr[0])
    ax_c = fig.add_subplot(gr[1])

    norm = Normalize(vmin=VLIM[0], vmax=VLIM[1])
    draw_heatmap(ax_map, z_mean, x_bins, y_bins, norm, t_break_map)
    draw_eos_vs_mat(ax_line, low, high, bp_dry, fits)
    draw_colorbar(fig, cax, norm)
    draw_pep725(ax_b, pep)
    draw_spruce(ax_c, spruce)

    for ax, letter in ((ax_map, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.text(-0.11 if ax is ax_map else -0.16, 1.02, letter, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="bottom", ha="left")
    for ax in (ax_map, ax_line, ax_b, ax_c):
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.8)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp, f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
