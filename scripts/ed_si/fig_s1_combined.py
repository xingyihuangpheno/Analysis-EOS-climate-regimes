#!/usr/bin/env python3
"""Fig. S1: GIMMS EOS across MAT for forest pixels with MAP below successive thresholds (700 ... 1400 mm)."""
import os
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import f, linregress

ROOT = Path(__file__).resolve().parents[2]
GIMMS_PHENOLOGY_DIR = ROOT / "data/raw/satellite_data/images/PKU-GIMMS/phenology"
GIMMS_PHENOLOGY_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"
VEG_FP = ROOT / "data/raw/veg_class_data/tables/veg_class.csv"
CLIM_DIR = ROOT / "data/raw/climate_data/tables/climate_data"
T_PATHS = [CLIM_DIR / "temp/temp-1982-1999.csv", CLIM_DIR / "temp/temp-2000-2024.csv"]
P_PATHS = [CLIM_DIR / "prcp/prcp-1982-1999.csv", CLIM_DIR / "prcp/prcp-2000-2024.csv"]
OUT_DIR = ROOT / "figures/supplementary"
OUT_STEM = "Fig_S1"

YEARS = list(range(1982, 2023))
MIN_BIN_COUNT = 20
THRESHOLDS_MM = list(range(700, 1401, 100))
LINE_COLOR = "#e03c31"
FIT_COLOR = "#e4542a"

FS_LABEL = 13
FS_TICK = 11
FS_TITLE = 13
FS_ANNOT = 11


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_gimms_snowfilter_sos_eos(df, years):
    lons, lats = df["longitude"].values, df["latitude"].values
    n = len(df)
    sample_year = next(y for y in years
                       if (GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=y)).exists())
    with rasterio.open(GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=sample_year)) as src:
        transform, height, width = src.transform, src.height, src.width
    rows, cols = rasterio.transform.rowcol(transform, lons, lats)
    rows, cols = np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)
    valid_rc = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)

    new = {}
    for year in years:
        fp = GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=year)
        if not fp.exists():
            print(f"  missing phenology file: {fp}", flush=True)
            new[f"sos_{year}"] = np.nan
            new[f"eos_{year}"] = np.nan
            continue
        with rasterio.open(fp) as src:
            sos_band, eos_band = src.read(1), src.read(2)
        sos = np.full(n, np.nan, dtype=np.float32)
        eos = np.full(n, np.nan, dtype=np.float32)
        sos[valid_rc] = sos_band[rows[valid_rc], cols[valid_rc]]
        eos[valid_rc] = eos_band[rows[valid_rc], cols[valid_rc]]
        sos[~np.isfinite(sos)] = np.nan
        eos[~np.isfinite(eos)] = np.nan
        new[f"sos_{year}"] = sos
        new[f"eos_{year}"] = eos
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(new)], axis=1).set_index(df.index)


def _load_annual_climate_for_coords(lons, lats, years):
    key = set(zip(np.round(lons, 5), np.round(lats, 5)))
    years = set(int(y) for y in years)
    coords = pd.DataFrame({"longitude": lons, "latitude": lats})
    coords["_k"] = list(zip(np.round(coords["longitude"], 5), np.round(coords["latitude"], 5)))

    def load_tables(paths, prefix):
        hits = []
        for fp in paths:
            cols = pd.read_csv(fp, nrows=0).columns
            ycols = [c for c in cols if c.startswith(prefix) and int(c.split("_")[-1]) in years]
            if not ycols:
                continue
            tab = pd.read_csv(fp, usecols=["longitude", "latitude"] + ycols)
            mask = [(round(lo, 5), round(la, 5)) in key
                    for lo, la in zip(tab["longitude"].tolist(), tab["latitude"].tolist())]
            sub = tab.loc[mask]
            if len(sub):
                hits.append(sub)
        if not hits:
            return coords[["longitude", "latitude"]].copy()
        df = pd.concat(hits, ignore_index=True)
        df["_k"] = list(zip(np.round(df["longitude"], 5), np.round(df["latitude"], 5)))
        ycols = [c for c in df.columns if c.startswith(prefix)]
        df = df.groupby("_k", as_index=False)[ycols].first()
        return coords[["_k"]].merge(df, on="_k", how="left")

    print("  loading annual T from climate tables...", flush=True)
    tdf = load_tables(T_PATHS, "annual_t_")
    print("  loading annual P from climate tables...", flush=True)
    pdf = load_tables(P_PATHS, "annual_p_")
    out = coords[["longitude", "latitude"]].copy()
    for c in tdf.columns:
        if c.startswith("annual_t_"):
            out[c] = tdf[c].values
    for c in pdf.columns:
        if c.startswith("annual_p_"):
            out[c] = pdf[c].values
    return out


def read_gimms_forest():
    veg_class = pd.read_csv(VEG_FP)
    forest = veg_class[veg_class["veg_class"].isin([12, 13, 14])].copy()
    df_sat = _load_annual_climate_for_coords(forest["longitude"].values, forest["latitude"].values, YEARS)
    df = forest.merge(df_sat, on=["longitude", "latitude"], how="inner")
    df = df[df["veg_class"].isin([12, 13, 14])]

    t_cols = [c for c in df.columns if "annual_t" in c]
    p_cols = [c for c in df.columns if "annual_p" in c]
    years = [str(y) for y in YEARS]
    df = load_gimms_snowfilter_sos_eos(df, YEARS)
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    sos_cols = [c for c in df.columns if c.startswith("sos_")]

    keep = [c for c in eos_cols + t_cols + p_cols + sos_cols if any(y in c for y in years)]
    df = df[keep + ["latitude", "longitude", "veg_class"]].copy()
    t_cols_df = [c for c in df.columns if "annual_t" in c]
    df[t_cols_df] = df[t_cols_df] - 273.5  # K -> C
    df.columns = df.columns.str.replace(r"\D*(\d{4})$", lambda m: f"{m.group(0)[0:-4]}{m.group(1)}", regex=True)
    df["annual_t"] = df[[c for c in df.columns if "annual_t" in c]].mean(axis=1)
    df["annual_p"] = df[[c for c in df.columns if "annual_p" in c]].mean(axis=1)
    df["eos"] = df[[c for c in df.columns if c.startswith("eos_")]].mean(axis=1)
    df["sos"] = df[[c for c in df.columns if c.startswith("sos_")]].mean(axis=1)
    df = df[df["eos"].notna()].copy()
    # filter
    return df[(df["annual_t"] >= -20) & (df["annual_t"] <= 20) &
              (df["annual_p"] >= 0) & (df["annual_p"] <= 4)]


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def compute_temp_precip_grid(x_mat, y_map_mm, z_eos, min_z_count, x_edges=None, y_edges=None):
    if x_edges is None:
        x_edges = np.arange(-7, 20.25, 0.25)
    if y_edges is None:
        y_edges = np.arange(300, 1850, 100)
    n_x, n_y = len(x_edges) - 1, len(y_edges) - 1
    z_mean = np.full((n_x, n_y), np.nan)
    z_std = np.full((n_x, n_y), np.nan)
    z_count = np.zeros((n_x, n_y), dtype=int)
    for i in range(n_x):
        in_x = (x_mat >= x_edges[i]) & (x_mat < x_edges[i + 1])
        for j in range(n_y):
            mask = in_x & (y_map_mm >= y_edges[j]) & (y_map_mm < y_edges[j + 1])
            n = int(np.sum(mask))
            if n >= min_z_count:
                z_mean[i, j] = np.nanmean(z_eos[mask])
                z_std[i, j] = np.nanstd(z_eos[mask])
                z_count[i, j] = n
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    y_centers = 0.5 * (y_edges[:-1] + y_edges[1:])
    return z_mean, z_std, z_count, x_centers, y_centers, x_edges, y_edges


def _piecewise_pred(mids, means, bp):
    left, right = mids <= bp, mids >= bp
    s1, i1, *_ = linregress(mids[left], means[left])
    s2, i2, *_ = linregress(mids[right], means[right])
    pred = np.empty_like(means)
    pred[left] = s1 * mids[left] + i1
    pred[right] = s2 * mids[right] + i2
    both = left & right
    if both.any():
        pred[both] = 0.5 * ((s1 * mids[both] + i1) + (s2 * mids[both] + i2))
    return pred


def find_breakpoint_on_means(mids, means, min_seg=10, sse_improve_min=0.015, alpha=0.05):
    mids = np.asarray(mids, dtype=float)
    means = np.asarray(means, dtype=float)
    ok = np.isfinite(mids) & np.isfinite(means)
    mids, means = mids[ok], means[ok]
    if len(mids) < 2 * min_seg:
        return np.nan, False
    peak = float(mids[int(np.nanargmax(means))])
    best_sse, best_bp = np.inf, np.nan
    for bp in mids[mids >= peak]:
        if (mids <= bp).sum() < min_seg or (mids >= bp).sum() < min_seg:
            continue
        sse = np.sum((means - _piecewise_pred(mids, means, bp)) ** 2)
        if sse < best_sse:
            best_sse, best_bp = sse, float(bp)
    if not np.isfinite(best_bp):
        return np.nan, False
    sse_p = float(np.sum((means - _piecewise_pred(mids, means, best_bp)) ** 2))
    s_s, i_s, *_ = linregress(mids, means)
    sse_s = float(np.sum((means - (s_s * mids + i_s)) ** 2))
    df2 = len(mids) - 4
    if df2 <= 0 or sse_p <= 0 or sse_s <= 0:
        return best_bp, False
    Fstat = ((sse_s - sse_p) / 2) / (sse_p / df2)
    p_val = 1 - f.cdf(Fstat, 2, df2)
    return best_bp, bool(p_val < alpha and (sse_s - sse_p) / sse_s >= sse_improve_min)


def format_p(p):
    if not np.isfinite(p):
        return "p=NA"
    if p < 0.01:
        return "p<0.01"
    if p < 0.05:
        return "p<0.05"
    return f"p={p:.2f}"


def mat_profile(grid, T):
    """Pooled (count-weighted) mean and SD of EOS per MAT bin over MAP columns < T."""
    z_mean, z_std, z_count, x_c, _, _, y_edges = grid
    js = [j for j in range(len(y_edges) - 1) if y_edges[j + 1] <= T]
    mids, yline, yerr, npix = [], [], [], []
    for i, xc in enumerate(x_c):
        m, s, w = z_mean[i, js], z_std[i, js], z_count[i, js].astype(float)
        ok = np.isfinite(m) & (w > 0)
        if ok.sum() == 0:
            continue
        mu = np.average(m[ok], weights=w[ok])
        if ok.sum() == 1:
            sd = float(s[ok][0]) if np.isfinite(s[ok][0]) else np.nan
        else:
            var = np.nansum(w[ok] * (np.nan_to_num(s[ok], nan=0.0) ** 2 + (m[ok] - mu) ** 2)) / np.sum(w[ok])
            sd = float(np.sqrt(max(var, 0.0)))
        mids.append(xc)
        yline.append(mu)
        yerr.append(sd)
        npix.append(int(np.sum(w[ok])))
    return js, np.asarray(mids, float), np.asarray(yline, float), np.asarray(yerr, float), npix


# ----------------------------------------------------------------------------
# Panel
# ----------------------------------------------------------------------------
def draw_threshold_panel(ax, grid, T, ylabel=False):
    label = f"MAP < {T:.0f} mm"
    ax.set_ylim(240, 320)
    ax.set_yticks(np.arange(240, 321, 20))
    ax.tick_params(labelsize=FS_TICK)
    ax.text(0.02, 0.98, label, transform=ax.transAxes, ha="left", va="top", fontsize=FS_TITLE)
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    if ylabel:
        ax.set_ylabel("EOS (DOY)", fontsize=FS_LABEL)

    js, mids, yline, yerr, npix = mat_profile(grid, T)
    if not js or len(mids) < 2:
        ax.text(0.5, 0.5, "insufficient grid cells", transform=ax.transAxes,
                ha="center", va="center", color="gray")
        return None

    ax.fill_between(mids, yline - yerr, yline + yerr, color=LINE_COLOR, alpha=0.15, lw=0)
    ax.plot(mids, yline, color=LINE_COLOR, lw=2, alpha=0.9)

    bp, use_bp = find_breakpoint_on_means(mids, yline, min_seg=10)
    row = {"threshold": label, "n_mat_bins": len(mids), "n_pixels": int(np.sum(npix))}
    if use_bp and np.isfinite(bp):
        ax.axvline(bp, color=FIT_COLOR, ls="-", lw=1.5, alpha=0.5)
        below, above = mids <= bp, mids >= bp
        slope1 = slope2 = p1 = p2 = np.nan
        if below.sum() >= 2:
            slope1, i1, _, p1, _ = linregress(mids[below], yline[below])
            xf = np.linspace(mids[below].min(), mids[below].max(), 50)
            ax.plot(xf, slope1 * xf + i1, ls="--", color=FIT_COLOR, lw=2)
        if above.sum() >= 2:
            slope2, i2, _, p2, _ = linregress(mids[above], yline[above])
            xf = np.linspace(mids[above].min(), mids[above].max(), 50)
            ax.plot(xf, slope2 * xf + i2, ls="--", color=FIT_COLOR, lw=2)
        ax.text(0.02, 0.02, f"Slope={slope1:.2f}\n{format_p(p1)}", transform=ax.transAxes,
                fontsize=FS_ANNOT, ha="left", va="bottom")
        ax.text(0.98, 0.02, f"Slope={slope2:.2f}\n{format_p(p2)}", transform=ax.transAxes,
                fontsize=FS_ANNOT, ha="right", va="bottom", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        row.update(fit="breakpoint", bp_C=bp, left_slope=slope1, right_slope=slope2)
    else:
        slope, intercept, _, p_val, _ = linregress(mids, yline)
        xf = np.linspace(mids.min(), mids.max(), 50)
        ax.plot(xf, slope * xf + intercept, ls="--", color=FIT_COLOR, lw=2)
        ax.text(0.02, 0.02, f"Slope={slope:.2f}\n{format_p(p_val)}", transform=ax.transAxes,
                fontsize=FS_ANNOT, ha="left", va="bottom")
        row.update(fit="linear", linear_slope=slope)
    return row


def main():
    t0 = time.time()
    df = read_gimms_forest()
    print(f"GIMMS forest pixels after filters: {len(df)} ({time.time() - t0:.0f}s)")
    grid = compute_temp_precip_grid(df["annual_t"].to_numpy(float), df["annual_p"].to_numpy(float) * 1000.0,
                                    df["eos"].to_numpy(float), min_z_count=MIN_BIN_COUNT)

    n_cols = 4
    n_rows = int(np.ceil(len(THRESHOLDS_MM) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3.6 * n_rows), sharey=True)
    rows = []
    for k, (ax, T) in enumerate(zip(axes.flat, THRESHOLDS_MM)):
        r = draw_threshold_panel(ax, grid, T, ylabel=(k % n_cols == 0))
        if r:
            rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))

    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{OUT_STEM}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp, f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
