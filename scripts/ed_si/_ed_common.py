"""Shared data loading and drawing for Extended Data Figs. 1-3."""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import f as f_dist
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw"
OUT_DIR = ROOT / "figures/extended_data"

VEG_FP = DATA / "veg_class_data/tables/veg_class.csv"
PHENO_CLIM_DIR = DATA / "satellite_data/tables/phenology_climate"
GIMMS_PHENOLOGY_DIR = DATA / "satellite_data/images/PKU-GIMMS/phenology"
GIMMS_PHENOLOGY_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"
CLIM_DIR = DATA / "climate_data/tables/climate_data"
T_PATHS = [CLIM_DIR / "temp/temp-1982-1999.csv", CLIM_DIR / "temp/temp-2000-2024.csv"]
P_PATHS = [CLIM_DIR / "prcp/prcp-1982-1999.csv", CLIM_DIR / "prcp/prcp-2000-2024.csv"]

CMAP = LinearSegmentedColormap.from_list(
    "custom_cmap",
    ["#0b3c68", "#165188", "#2066a8", "#4d91c4", "#8ec1da",
     "#fbebe1", "#f6d6c2", "#d47264", "#c14d48", "#ae282c"],
)
RED = "#e03c31"
RED_FIT = "#e4542a"

# Font sizes
FS_LABEL = 11
FS_TICK = 9.5
FS_ANNOT = 9
FS_REGION = 8.5
FS_PANEL = 13
FS_TITLE = 13


# ============================================================================
# Data loading
# ============================================================================
def _finish_table(df, years, eos_cols, t_cols, p_cols, sos_cols):
    """Common final cleaning of the satellite phenology tables."""
    cols = years
    df = df[[c for c in eos_cols + t_cols + p_cols + sos_cols if any(y in c for y in cols)]
            + ["latitude", "longitude", "veg_class"]].copy()
    t_cols_df = [c for c in df.columns if "annual_t" in c]
    df[t_cols_df] = df[t_cols_df] - 273.5  # Convert temperature
    df["annual_t"] = df[[c for c in df.columns if "annual_t" in c]].mean(axis=1)
    df["annual_p"] = df[[c for c in df.columns if "annual_p" in c]].mean(axis=1)
    df["eos"] = df[[c for c in df.columns if c.startswith("eos_")]].mean(axis=1)
    df["sos"] = df[[c for c in df.columns if c.startswith("sos_")]].mean(axis=1)
    return df


def read_modis_viirs(satellite, veg_classes=(12, 13, 14)):
    """MODIS or VIIRS phenology table (all forest types)."""
    fp = PHENO_CLIM_DIR / f"{satellite}.csv"
    header = pd.read_csv(fp, nrows=0).columns
    use = ["latitude", "longitude"] + [c for c in header if any(k in c for k in ("eos", "annual_t", "annual_p", "sos"))]
    df_sat = pd.read_csv(fp, usecols=use, engine="pyarrow")
    veg = pd.read_csv(VEG_FP)
    df = pd.merge(df_sat, veg, on=["latitude", "longitude"], how="inner")
    df = df[df["veg_class"].isin(list(veg_classes))]

    eos_cols = [c for c in df.columns if "eos" in c]
    t_cols = [c for c in df.columns if "annual_t" in c]
    p_cols = [c for c in df.columns if "annual_p" in c]
    sos_cols = [c for c in df.columns if "sos" in c]
    years = [str(y) for y in (range(2001, 2024) if satellite == "modis" else range(2013, 2023))]
    mask_sos = (df[sos_cols] < 0).any(axis=1)
    mask_eos = (df[eos_cols] > 365).any(axis=1)
    df = df[~(mask_sos | mask_eos)].copy()
    return _finish_table(df, years, eos_cols, t_cols, p_cols, sos_cols)


def _load_annual_climate_for_coords(lons, lats, years):
    """Annual T and P per coordinate (first match on coordinates rounded to 5 decimals)."""
    years = set(int(y) for y in years)
    coords = pd.DataFrame({"longitude": lons, "latitude": lats})
    coords["_lo"] = np.round(coords["longitude"], 5)
    coords["_la"] = np.round(coords["latitude"], 5)
    key = coords[["_lo", "_la"]].drop_duplicates()

    def load(paths, prefix):
        hits = []
        for fp in paths:
            cols = pd.read_csv(fp, nrows=0).columns
            ycols = [c for c in cols if c.startswith(prefix) and int(c.split("_")[-1]) in years]
            if not ycols:
                continue
            print(f"  reading {fp.name} ({len(ycols)} cols)", flush=True)
            tab = pd.read_csv(fp, usecols=["longitude", "latitude"] + ycols, engine="pyarrow")
            tab = tab.assign(_lo=np.round(tab["longitude"].to_numpy(), 5),
                             _la=np.round(tab["latitude"].to_numpy(), 5))
            sub = tab.merge(key, on=["_lo", "_la"], how="inner")
            if len(sub):
                hits.append(sub.drop(columns=["longitude", "latitude"]))
        df = pd.concat(hits, ignore_index=True)
        ycols = [c for c in df.columns if c.startswith(prefix)]
        return df.groupby(["_lo", "_la"], as_index=False)[ycols].first()

    tdf = load(T_PATHS, "annual_t_")
    pdf = load(P_PATHS, "annual_p_")
    out = coords.merge(tdf, on=["_lo", "_la"], how="left").merge(pdf, on=["_lo", "_la"], how="left")
    return out.drop(columns=["_lo", "_la"])


def _load_gimms_snowfilter_sos_eos(df, years):
    import rasterio
    from rasterio.transform import rowcol

    n = len(df)
    sample = next(y for y in years if (GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=y)).exists())
    with rasterio.open(GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=sample)) as src:
        transform, height, width = src.transform, src.height, src.width
    rows, cols = rowcol(transform, df["longitude"].values, df["latitude"].values)
    rows, cols = np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)
    valid = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    new = {}
    for year in years:
        fp = GIMMS_PHENOLOGY_DIR / GIMMS_PHENOLOGY_PATTERN.format(year=year)
        if not fp.exists():
            print(f"  missing phenology file: {fp}", flush=True)
            new[f"sos_{year}"] = np.full(n, np.nan)
            new[f"eos_{year}"] = np.full(n, np.nan)
            continue
        with rasterio.open(fp) as src:
            sos_band, eos_band = src.read(1), src.read(2)
        sos = np.full(n, np.nan, dtype=np.float32)
        eos = np.full(n, np.nan, dtype=np.float32)
        sos[valid] = sos_band[rows[valid], cols[valid]]
        eos[valid] = eos_band[rows[valid], cols[valid]]
        sos[~np.isfinite(sos)] = np.nan
        eos[~np.isfinite(eos)] = np.nan
        new[f"sos_{year}"] = sos
        new[f"eos_{year}"] = eos
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(new)], axis=1)


GIMMS_YEARS = list(range(1982, 2023))


def _gimms_raw_forest_1114():
    """Forest pixels (veg classes 11-14) with annual T/P 1982-2022 and GIMMS SOS/EOS."""
    cache_dir = os.environ.get("ED_CACHE_DIR")
    cache = Path(cache_dir) / "gimms_forest1114_raw.pkl" if cache_dir else None
    if cache is not None and cache.exists():
        print(f"  using cached GIMMS table {cache}", flush=True)
        return pd.read_pickle(cache)
    veg = pd.read_csv(VEG_FP)
    forest = veg[veg["veg_class"].isin([11, 12, 13, 14])].copy()
    print("  loading annual T/P from climate tables...", flush=True)
    clim = _load_annual_climate_for_coords(forest["longitude"].values, forest["latitude"].values, GIMMS_YEARS)
    df = forest.merge(clim, on=["longitude", "latitude"], how="inner")
    print("  sampling snow-filter GIMMS SOS/EOS GeoTIFFs...", flush=True)
    df = _load_gimms_snowfilter_sos_eos(df, GIMMS_YEARS)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
    return df


def read_gimms(veg_classes, require):
    """GIMMS phenology table."""
    df = _gimms_raw_forest_1114()
    df = df[df["veg_class"].isin(list(veg_classes))].copy()
    years = [str(y) for y in GIMMS_YEARS]
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    sos_cols = [c for c in df.columns if c.startswith("sos_")]
    t_cols = [c for c in df.columns if "annual_t" in c]
    p_cols = [c for c in df.columns if "annual_p" in c]
    df = _finish_table(df, years, eos_cols, t_cols, p_cols, sos_cols)
    return df[df[require].notna()].copy()


def climate_filter(df):
    return df[(df["annual_t"] >= -20) & (df["annual_t"] <= 20) &
              (df["annual_p"] >= 0) & (df["annual_p"] <= 4)]


def filter_extremes(df, x_col, y_col, z_col):
    x_all = df[x_col].values
    y_all = df[y_col].values * 1000
    z_all = df[z_col].values
    x_low, x_high = np.nanpercentile(x_all, [0, 100])
    y_low, y_high = np.nanpercentile(y_all, [0, 100])
    mask = (x_all >= x_low) & (x_all <= x_high) & (y_all >= y_low) & (y_all <= y_high)
    return x_all[mask], y_all[mask], z_all[mask]


# ============================================================================
# Shared statistics
# ============================================================================
def bin_to_half_degree(vals):
    return np.floor(vals * 2) / 2 + 0.25


def binned_stats(x_vals, z_vals, bins, x_min, x_max):
    means, stds, mids = [], [], []
    for xm in bins:
        if xm < x_min or xm > x_max:
            continue
        mask = x_vals == xm
        if np.any(mask):
            means.append(np.nanmean(z_vals[mask]))
            stds.append(np.nanstd(z_vals[mask]))
            mids.append(xm)
    return np.array(mids), np.array(means), np.array(stds)


def shift_breakpoint_left(mids, bp):
    if not np.isfinite(bp):
        return bp
    mids = np.asarray(mids, dtype=float)
    left = mids[np.isfinite(mids) & (mids < bp)]
    if len(left) == 0:
        return float(bp)
    return float(np.max(left))


def _piecewise_pred(xd, zd, bp):
    left, right = xd <= bp, xd >= bp
    s1, i1, *_ = linregress(xd[left], zd[left])
    s2, i2, *_ = linregress(xd[right], zd[right])
    pred = np.empty_like(zd)
    pred[left] = s1 * xd[left] + i1
    pred[right] = s2 * xd[right] + i2
    both = left & right
    if both.any():
        pred[both] = 0.5 * ((s1 * xd[both] + i1) + (s2 * xd[both] + i2))
    return pred


def piecewise_breakpoint(xd, zd, mids, means, min_seg=20):
    """Breakpoint search with F-test acceptance."""
    mids = np.asarray(mids, dtype=float)
    means = np.asarray(means, dtype=float)
    peak = np.nan
    if len(mids) and np.any(np.isfinite(means)):
        peak = float(mids[int(np.nanargmax(means))])
    candidates = mids[np.isfinite(mids) & (mids >= peak)] if np.isfinite(peak) else mids
    best_sse, bp_best = np.inf, np.nan
    for bp in candidates:
        if (xd <= bp).sum() < min_seg or (xd >= bp).sum() < min_seg:
            continue
        sse = np.sum((zd - _piecewise_pred(xd, zd, bp)) ** 2)
        if sse < best_sse:
            best_sse, bp_best = sse, float(bp)
    bp_best = shift_breakpoint_left(mids, bp_best)
    accepted = False
    if not np.isnan(bp_best):
        sse_p = np.sum((zd - _piecewise_pred(xd, zd, bp_best)) ** 2)
        s_s, i_s, *_ = linregress(xd, zd)
        sse_s = np.sum((zd - (s_s * xd + i_s)) ** 2)
        df2 = len(xd) - 4
        if df2 > 0:
            F = ((sse_s - sse_p) / 2) / (sse_p / df2)
            p_val = 1 - f_dist.cdf(F, 2, df2)
            if p_val < 0.05 and (sse_s - sse_p) / sse_s >= 0.015:
                accepted = True
    return bp_best, accepted


def format_p(p):
    if p < 0.01:
        return "p<0.01"
    if p < 0.05:
        return "p<0.05"
    return f"p={p:.2f}"


# ============================================================================
# EOS heatmap + line plot
# ============================================================================
EOS_SAT = {
    # thresh, default t_break, dry lims, wet lims, R2 label positions
    "gimms": dict(thresh=900, t_def=7.25, dlim=(-6.5, 12), wlim=(-4.5, 20), pos1=(0.1, 0.5), pos2=(0.7, 0.2)),
    "modis": dict(thresh=1000, t_def=6.75, dlim=(-7.5, 13), wlim=(-3.5, 20), pos1=(0.1, 0.3), pos2=(0.7, 0.2)),
    "viirs": dict(thresh=1100, t_def=7.25, dlim=(-7.5, 13.5), wlim=(-3.5, 20), pos1=(0.1, 0.25), pos2=(0.7, 0.2)),
}
X_DISPLAY = (-7, 20)


def eos_binned_means(x, y, z, min_z_count):
    x_bins = np.arange(-7, 20.5, 0.5)
    y_bins = np.arange(300, 1850, 100)
    z_mean = np.full((len(x_bins) - 1, len(y_bins) - 1), np.nan)
    z_count = np.zeros((len(x_bins) - 1, len(y_bins) - 1))
    for i in range(len(x_bins) - 1):
        for j in range(len(y_bins) - 1):
            mask = (x >= x_bins[i]) & (x < x_bins[i + 1]) & (y >= y_bins[j]) & (y < y_bins[j + 1])
            if np.sum(mask) >= min_z_count:
                z_mean[i, j] = np.nanmean(z[mask])
                z_count[i, j] = np.sum(mask)
    x_step, y_step = x_bins[1] - x_bins[0], y_bins[1] - y_bins[0]
    x_edges = np.concatenate([[x_bins[0] - x_step / 2], x_bins + x_step / 2])
    y_edges = np.concatenate([[y_bins[0] - y_step / 2], y_bins + y_step / 2])
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    print(f"  max count of grid: {np.nanmax(z_count)}")
    return z_mean, x_centers, y_centers


def eos_dry_breakpoint(x, y, z, satellite):
    """Dry-region breakpoint drawn on the heat map."""
    c = EOS_SAT[satellite]
    dry = (y < c["thresh"]) & np.isfinite(x) & np.isfinite(z) & (x >= c["dlim"][0]) & (x <= c["dlim"][1])
    xd, zd = np.asarray(x[dry], float), np.asarray(z[dry], float)
    xb = bin_to_half_degree(xd)
    mids, means = [], []
    for xm in np.unique(np.sort(xb)):
        m = xb == xm
        if np.any(m):
            mids.append(xm)
            means.append(np.nanmean(zd[m]))
    if not mids:
        return np.nan
    bp, ok = piecewise_breakpoint(xd, zd, mids, means)
    return bp if ok else np.nan


def _imshow_grid(ax, z_mean, x_bins, y_bins, norm):
    x_step, y_step = x_bins[1] - x_bins[0], y_bins[1] - y_bins[0]
    x_edges = np.concatenate([[x_bins[0] - x_step / 2], x_bins + x_step / 2])
    y_edges = np.concatenate([[y_bins[0] - y_step / 2], y_bins + y_step / 2])
    return ax.imshow(z_mean.T, origin="lower", extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
                     cmap=CMAP, norm=norm, aspect="auto")


def _style_heatmap_axes(ax, y_display):
    ax.set_xlim(*X_DISPLAY)
    ax.set_ylim(*y_display)
    ax.set_yticks([400, 800, 1200, 1600])
    ax.set_ylabel("MAP (mm/year)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.tick_params(axis="x", labelbottom=False)


def draw_eos_heatmap(ax, x, y, z, vlim, min_z_count, satellite):
    y_display = (200, 1750)
    z_mean, x_bins, y_bins = eos_binned_means(x, y, z, min_z_count)
    norm = Normalize(vmin=vlim[0], vmax=vlim[1])
    _imshow_grid(ax, z_mean, x_bins, y_bins, norm)
    _style_heatmap_axes(ax, y_display)

    c = EOS_SAT[satellite]
    bp = eos_dry_breakpoint(x, y, z, satellite)
    t_break = bp if np.isfinite(bp) else c["t_def"]
    ax.axhline(y=c["thresh"], color="black", linestyle="--", linewidth=1.0)
    ax.vlines(x=t_break, ymin=ax.get_ylim()[0], ymax=c["thresh"], colors="black", linestyles="--", linewidth=1.0)
    ax.text(X_DISPLAY[0] + 0.5, y_display[1] - 50, "Wet regions", ha="left", va="top", fontsize=FS_REGION)
    ax.text(X_DISPLAY[0] + 0.5, y_display[0] + 50, "Cold-dry regions", ha="left", va="bottom", fontsize=FS_REGION)
    ax.text(X_DISPLAY[1] - 0.5, y_display[0] + 50, "Hot-dry regions", ha="right", va="bottom", fontsize=FS_REGION)
    print(f"  heatmap dry breakpoint: {bp}")
    return norm


def _region_legend(ax, loc):
    handles = [Line2D([0], [0], color="gray", lw=5, label="Wet regions"),
               Line2D([0], [0], color=RED, lw=5, label="Dry regions")]
    leg = ax.legend(handles=handles, fontsize=FS_ANNOT, frameon=False, loc=loc,
                    handlelength=1.0, handleheight=0.8)
    for line in leg.get_lines():
        line.set_linewidth(7)
    return leg


def draw_eos_line(ax, x, y, z, satellite, ylabel="EOS (DOY)"):
    """EOS across MAT for dry and wet regions, with the breakpoint fits."""
    c = EOS_SAT[satellite]
    low_mask, high_mask = y < c["thresh"], y >= c["thresh"]
    x_binned = bin_to_half_degree(x)
    bin_mids = np.unique(np.sort(x_binned))
    mids_low, z_low_mean, z_low_std = binned_stats(x_binned[low_mask], z[low_mask], bin_mids, *c["dlim"])
    mids_high, z_high_mean, z_high_std = binned_stats(x_binned[high_mask], z[high_mask], bin_mids, *c["wlim"])

    ax.fill_between(mids_high, z_high_mean - z_high_std, z_high_mean + z_high_std, color="gray", alpha=0.15, zorder=1)
    ax.plot(mids_high, z_high_mean, color="gray", lw=2, alpha=0.6, zorder=1)
    ax.fill_between(mids_low, z_low_mean - z_low_std, z_low_mean + z_low_std, color=RED, alpha=0.15, zorder=2)
    ax.plot(mids_low, z_low_mean, color=RED, lw=2, alpha=0.6, zorder=3)

    # Dry-region breakpoint
    xd, zd = x[low_mask], z[low_mask]
    ok = np.isfinite(xd) & np.isfinite(zd) & (xd >= c["dlim"][0]) & (xd <= c["dlim"][1])
    xd, zd = xd[ok], zd[ok]
    bp, dry_has_bp = piecewise_breakpoint(xd, zd, mids_low, z_low_mean)

    stats = {"breakpoint": bp if dry_has_bp else np.nan}
    valid = np.isfinite(mids_low) & np.isfinite(z_low_mean)
    xv, zv = mids_low[valid], z_low_mean[valid]
    fit_kw = dict(linestyle="--", color=RED_FIT, linewidth=2.5, zorder=4)
    txt_kw = dict(transform=ax.transAxes, fontsize=FS_ANNOT, color=RED, ha="left", va="bottom", zorder=5)
    if not np.isnan(bp) and dry_has_bp:
        below, above = xv <= bp, xv >= bp
        if below.sum() >= 2:
            s1, i1, r1, p1, _ = linregress(xv[below], zv[below])
            xf = np.linspace(xv[below].min(), xv[below].max(), 100)
            ax.plot(xf, s1 * xf + i1, **fit_kw)
            ax.text(*c["pos1"], f"R²={r1 ** 2:.2f}, {format_p(p1)}", **txt_kw)
            stats["before"] = (r1 ** 2, p1)
        if above.sum() >= 2:
            s2, i2, r2, p2, _ = linregress(xv[above], zv[above])
            xf = np.linspace(xv[above].min(), xv[above].max(), 100)
            ax.plot(xf, s2 * xf + i2, **fit_kw)
            ax.text(*c["pos2"], f"R²={r2 ** 2:.2f}, {format_p(p2)}", **txt_kw)
            stats["after"] = (r2 ** 2, p2)
        ax.axvline(bp, color=RED_FIT, linestyle="-", linewidth=2, alpha=0.5, zorder=4)
        ax.text(bp + 2, ax.get_ylim()[1] - 5, f"{bp:.2f}°C", color=RED_FIT, fontsize=FS_ANNOT + 0.5,
                ha="center", va="top", weight="bold", zorder=5)
    else:
        s, i, r, p, _ = linregress(xv, zv)
        xf = np.linspace(xv.min(), xv.max(), 100)
        ax.plot(xf, s * xf + i, **fit_kw)
        ax.text(*c["pos1"], f"R²={r ** 2:.2f}, {format_p(p)}", **txt_kw)
        stats["all"] = (r ** 2, p)

    _region_legend(ax, "upper left")
    ax.set_xlim(*X_DISPLAY)
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    print(f"  line-plot stats: {stats}")
    return stats


# ============================================================================
# SOS heatmap + line plot
# ============================================================================
SOS_SAT = {
    "gimms": dict(thresh=1000, t_line=7.25, dlim=(-6.5, 12), wlim=(-4.5, 20)),
    "modis": dict(thresh=1000, t_line=6.75, dlim=(-7.5, 13), wlim=(-3.5, 20)),
    "viirs": dict(thresh=1100, t_line=7.25, dlim=(-7.5, 13.5), wlim=(-3.5, 20)),
}


def sos_binned_means(x, y, z, min_z_count):
    bw_x, bw_y = 0.5, 100
    x_edges = np.arange(np.floor(x.min()), np.ceil(x.max()) + bw_x, bw_x)
    y_start = np.floor(y.min() / bw_y) * bw_y
    y_end = np.ceil(y.max() / bw_y) * bw_y
    y_edges = np.arange(y_start, y_end + bw_y, bw_y)
    z_sum, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=z)
    z_count, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    z_mean = np.full_like(z_sum, np.nan, dtype=np.float64)
    valid = z_count >= min_z_count
    z_mean[valid] = z_sum[valid] / z_count[valid]
    print(f"  max count of grid: {np.nanmax(z_count)}")
    return z_mean, (x_edges[:-1] + x_edges[1:]) / 2, (y_edges[:-1] + y_edges[1:]) / 2


def draw_sos_heatmap(ax, x, y, z, vlim, min_z_count, satellite):
    y_display = (300, 1750)
    z_mean, x_bins, y_bins = sos_binned_means(x, y, z, min_z_count)
    norm = Normalize(vmin=vlim[0], vmax=vlim[1])
    _imshow_grid(ax, z_mean, x_bins, y_bins, norm)
    _style_heatmap_axes(ax, y_display)
    c = SOS_SAT[satellite]
    ax.axhline(y=c["thresh"], color="black", linestyle="--", linewidth=1.0)
    ax.vlines(x=c["t_line"], ymin=ax.get_ylim()[0], ymax=c["thresh"], colors="black", linestyles="--", linewidth=1.0)
    ax.text(X_DISPLAY[1] - 0.5, y_display[1] - 50, "Wet regions", ha="right", va="top", fontsize=FS_REGION)
    ax.text(X_DISPLAY[1] - 0.5, y_display[0] + 50, "Hot-dry regions", ha="right", va="bottom", fontsize=FS_REGION)
    ax.text(X_DISPLAY[1] - 15, y_display[0] + 18, "Cold-dry regions", ha="right", va="bottom", fontsize=FS_REGION)
    return norm


def draw_sos_line(ax, x, y, z, satellite):
    c = SOS_SAT[satellite]
    low_mask, high_mask = y < c["thresh"], y >= c["thresh"]
    x_binned = bin_to_half_degree(x)
    bin_mids = np.unique(np.sort(x_binned))
    mids_low, z_low_mean, z_low_std = binned_stats(x_binned[low_mask], z[low_mask], bin_mids, *c["dlim"])
    mids_high, z_high_mean, z_high_std = binned_stats(x_binned[high_mask], z[high_mask], bin_mids, *c["wlim"])
    ax.fill_between(mids_low, z_low_mean - z_low_std, z_low_mean + z_low_std, color=RED, alpha=0.15)
    ax.plot(mids_low, z_low_mean, color=RED, lw=2)
    ax.fill_between(mids_high, z_high_mean - z_high_std, z_high_mean + z_high_std, color="gray", alpha=0.15)
    ax.plot(mids_high, z_high_mean, color="gray", lw=2)
    _region_legend(ax, "lower left")
    ax.set_xlim(*X_DISPLAY)
    ax.set_xlabel("MAT (°C)", fontsize=FS_LABEL)
    ax.set_ylabel("SOS (DOY)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)


# ============================================================================
# Layout helpers
# ============================================================================
def add_colorbar(fig, cax, norm, label, ticks):
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, extend="neither")
    cbar.set_ticks(ticks)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    cbar.ax.set_ylabel(label, fontsize=FS_LABEL)
    cbar.ax.tick_params(labelsize=FS_TICK)
    return cbar


def panel_title(ax, letter, name=None, x=-0.17, y=1.06, fontsize=FS_TITLE):
    """Bold lowercase letter, optionally followed by ', NAME' in regular weight."""
    t = ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize, fontweight="bold",
                va="bottom", ha="left")
    if name:
        ax.annotate(f", {name}", xycoords=t, xy=(1, 0), va="bottom", ha="left", fontsize=fontsize)
    return t


def frame(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = OUT_DIR / f"{name}.png"
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp)
    return fp
