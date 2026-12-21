#!/usr/bin/env python3
"""Preseason climate and SOS for every GIMMS forest pixel (Fig. 2, Fig. 3, model inputs)."""
import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _daily_climate as dc  # noqa: E402

YEARS = dc.YEARS
MONTH_DAYS = {m: 30 * m for m in range(1, 10)}
MAX_PRESEASON_DAYS = 270
VARS_TP = {"t": "daily_t", "p": "daily_p"}
VARS_R = {"r": "daily_r"}


def load_pixels():
    veg = pd.read_csv(dc.VEG_FP)
    forest = veg[veg["veg_class"].isin([11, 12, 13, 14])].copy()
    lons, lats = forest["longitude"].values, forest["latitude"].values
    print("  loading annual T/P from the climate tables...", flush=True)
    t = dc.load_annual(lons, lats, YEARS, dc.ANNUAL_T_PATHS, "annual_t_")
    p = dc.load_annual(lons, lats, YEARS, dc.ANNUAL_P_PATHS, "annual_p_")
    df = forest[["latitude", "longitude", "veg_class"]].reset_index(drop=True)
    df["annual_t"] = np.nanmean(t - 273.5, axis=1)   # K -> C
    df["annual_p"] = np.nanmean(p, axis=1)
    df = dc.load_gimms_sos_eos(df, YEARS)
    eos_cols = [f"eos_{y}" for y in YEARS]
    df = df[df[eos_cols].mean(axis=1).notna()].reset_index(drop=True)
    print(f"  pixels with EOS: {len(df)}", flush=True)
    return df


def extract(df, eos_mat, climate_vars, agg):
    """Mean (sum for agg 'sum') of each daily variable over 1-9 months before the long-term mean EOS."""
    lons, lats = df["longitude"].to_numpy(), df["latitude"].to_numpy()
    n, ny = len(df), len(YEARS)
    mean_eos = np.nanmean(eos_mat, axis=1)
    tiles = dc.build_tile_index(2000)
    loc = dc.assign_pixels_to_tiles(lons, lats, tiles)
    print("  on climate tiles:", sum(x is not None for x in loc), "/", n, flush=True)
    by_tile = defaultdict(list)
    for i, a in enumerate(loc):
        if a is not None and np.isfinite(mean_eos[i]):
            by_tile[a[0]].append(i)
    out = {v: {m: np.full((n, ny), np.nan, dtype=np.float32) for m in MONTH_DAYS} for v in climate_vars}
    t0 = time.time()
    for yi, year in enumerate(YEARS):
        print(f"  {year} ({yi + 1}/{ny})  elapsed={time.time() - t0:.0f}s", flush=True)
        for var, var_dir in climate_vars.items():
            for ti, idxs in by_tile.items():
                fp = dc.tile_file(var_dir, year, tiles[ti]["tile_key"])
                if fp is None:
                    continue
                idxs = np.asarray(idxs, dtype=np.int64)
                ends = np.floor(mean_eos[idxs]).astype(int)
                starts = np.maximum(1, ends - MAX_PRESEASON_DAYS)
                b0, b1 = int(starts.min()), int(ends.max())
                if b1 <= b0:
                    continue
                with rasterio.open(fp) as src:
                    b1_read = min(b1, src.count + 1)
                    if b1_read <= b0:
                        continue
                    stack = src.read(list(range(b0, b1_read)), out_dtype="float32")
                rows = np.array([loc[i][1] for i in idxs])
                cols = np.array([loc[i][2] for i in idxs])
                vals = stack[:, rows, cols].astype(np.float64, copy=False)
                if var == "t":
                    vals = vals - 273.15
                valid = np.isfinite(vals)
                z = np.zeros((1, vals.shape[1]))
                csum = np.vstack([z, np.cumsum(np.where(valid, vals, 0.0), axis=0)])
                ccnt = np.vstack([z, np.cumsum(valid.astype(np.float64), axis=0)])
                for m, ndays in MONTH_DAYS.items():
                    i0 = np.maximum(1, ends - ndays) - b0
                    i1 = ends - b0
                    ok = (i0 >= 0) & (i1 > i0) & (i1 <= vals.shape[0])
                    jj = np.where(ok)[0]
                    if not len(jj):
                        continue
                    sm = csum[i1[jj], jj] - csum[i0[jj], jj]
                    ct = ccnt[i1[jj], jj] - ccnt[i0[jj], jj]
                    good = ct > 0
                    jj, sm, ct = jj[good], sm[good], ct[good]
                    vals_out = sm if agg[var] == "sum" else sm / ct
                    out[var][m][idxs[jj], yi] = vals_out.astype(np.float32)
    print(f"  extract done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return float(pearsonr(x[ok], y[ok])[0])


def select(eos_mat, pre):
    """Per pixel, the 1-9 month series with the largest |r| with EOS, and its length in months."""
    n, ny = eos_mat.shape
    sel = np.full((n, ny), np.nan, dtype=np.float32)
    L = np.full(n, np.nan)
    for i in range(n):
        best_m, best = np.nan, -np.inf
        for m in MONTH_DAYS:
            r = corr(pre[m][i], eos_mat[i])
            if np.isfinite(r) and abs(r) > best:
                best, best_m = abs(r), m
        if np.isfinite(best_m):
            L[i] = best_m
            sel[i] = pre[int(best_m)][i]
    return sel, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=dc.ROOT / "data/processed/preseason_cache")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_pixels()
    eos_mat = df[[f"eos_{y}" for y in YEARS]].to_numpy(float)
    sos_mat = df[[f"sos_{y}" for y in YEARS]].to_numpy(float)
    coords = dict(latitude=df["latitude"].to_numpy(np.float64), longitude=df["longitude"].to_numpy(np.float64))
    years = np.array(YEARS)

    print("Preseason T/P...", flush=True)
    tp = extract(df, eos_mat, VARS_TP, {"t": "mean", "p": "sum"})
    np.savez_compressed(out / "forest_preseason_mean_eos_9m.npz", years=years, eos=eos_mat.astype(np.float32),
                        **coords, **{f"{v}_{m}m": tp[v][m] for v in VARS_TP for m in MONTH_DAYS})
    df[["latitude", "longitude", "veg_class", "annual_t", "annual_p"]].to_csv(out / "forest_preseason_meta.csv",
                                                                              index=False)
    t_sel, L_t = select(eos_mat, tp["t"])
    p_sel, L_p = select(eos_mat, tp["p"])
    np.savez_compressed(out / "forest_preseason_selected_tp.npz", years=years, **coords,
                        t_sel=t_sel, p_sel=p_sel, L_t=L_t, L_p=L_p)

    print("Preseason radiation...", flush=True)
    r = extract(df, eos_mat, VARS_R, {"r": "mean"})
    np.savez_compressed(out / "all_pixels_rad_mean_eos_9m.npz", years=years, **coords,
                        **{f"r_{m}m": r["r"][m] for m in MONTH_DAYS})
    _, L_r = select(eos_mat, r["r"])

    np.savez_compressed(out / "all_pixels_sos.npz", years=years, sos=sos_mat.astype(np.float32), **coords)
    pd.DataFrame({**coords, "preseason_t_months": L_t, "preseason_p_months": L_p,
                  "preseason_r_months": L_r}).to_csv(out / "all_pixels_fig2_preseason_lengths.csv", index=False)
    print(f"Saved to {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
