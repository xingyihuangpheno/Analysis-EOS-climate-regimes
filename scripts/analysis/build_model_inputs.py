#!/usr/bin/env python3
"""Model inputs on the CESM2 1.25 x 0.94 degree grid (Fig. 4, Fig. S5-S8)."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _daily_climate as dc  # noqa: E402

YEARS = dc.YEARS
N_YEARS = len(YEARS)
EOS_COLS = [f"eos_{y}" for y in YEARS]
SOS_COLS = [f"sos_{y}" for y in YEARS]
T_COLS = [f"preseason_t_{y}" for y in YEARS]
P_COLS = [f"preseason_p_{y}" for y in YEARS]
MIN_EVAL_YEARS = 10

# CESM2 grid nodes (latitude 30.6-90 N; longitude converted from 0-360 to -180-180)
GRID_LAT = np.array([
    30.62827225, 31.57068063, 32.51308901, 33.45549738, 34.39790576, 35.34031414, 36.28272251, 37.22513089,
    38.16753927, 39.10994764, 40.05235602, 40.9947644, 41.93717277, 42.87958115, 43.82198953, 44.76439791,
    45.70680628, 46.64921466, 47.59162304, 48.53403141, 49.47643979, 50.41884817, 51.36125654, 52.30366492,
    53.2460733, 54.18848168, 55.13089005, 56.07329843, 57.01570681, 57.95811518, 58.90052356, 59.84293194,
    60.78534031, 61.72774869, 62.67015707, 63.61256545, 64.55497382, 65.4973822, 66.43979058, 67.38219895,
    68.32460733, 69.26701571, 70.20942408, 71.15183246, 72.09424084, 73.03664921, 73.97905759, 74.92146597,
    75.86387435, 76.80628272, 77.7486911, 78.69109948, 79.63350785, 80.57591623, 81.51832461, 82.46073298,
    83.40314136, 84.34554974, 85.28795812, 86.23036649, 87.17277487, 88.11518325, 89.05759162, 90.0])
GRID_LON = np.arange(288) * 1.25 - 180


def snap(values, ref):
    return ref[np.abs(np.asarray(values, float)[:, None] - ref).argmin(axis=1)]


def to_cells(df):
    """Snap latitude/longitude to the grid and average all numeric columns per cell."""
    out = df.copy()
    out["latitude"] = snap(out["latitude"].values, GRID_LAT)
    out["longitude"] = snap(out["longitude"].values, GRID_LON)
    out = out.groupby(["latitude", "longitude"], as_index=False).mean(numeric_only=True)
    out["latitude"] = out["latitude"].round(8)
    out["longitude"] = out["longitude"].round(8)
    return out


def stage_a():
    veg = pd.read_csv(dc.VEG_FP)
    fine = veg[veg["veg_class"].isin([12, 13, 14])][["latitude", "longitude"]].drop_duplicates().reset_index(drop=True)
    print(f"  forest pixels: {len(fine)}", flush=True)
    fine = dc.load_gimms_sos_eos(fine, YEARS)
    fine41 = fine[fine[EOS_COLS].notna().all(axis=1) & fine[SOS_COLS].notna().all(axis=1)].reset_index(drop=True)
    fine41["latitude_c"] = snap(fine41["latitude"].values, GRID_LAT)
    fine41["longitude_c"] = snap(fine41["longitude"].values, GRID_LON)
    pix = to_cells(fine41[["latitude", "longitude"] + EOS_COLS + SOS_COLS])
    full = (pix[EOS_COLS].notna().sum(axis=1) == N_YEARS) & (pix[SOS_COLS].notna().sum(axis=1) == N_YEARS)
    pix = pix[full].reset_index(drop=True)
    print(f"  41-year pixels: {len(fine41)}  cells: {len(pix)}", flush=True)
    return fine41, pix


def daily_to_cells(cidx, n_cells, tiles, loc, var_dir, kelvin_to_c):
    """(cells, 366, years): mean of the daily values of each cell's fine pixels."""
    s = np.zeros((n_cells, 366, N_YEARS))
    c = np.zeros((n_cells, 366, N_YEARS), dtype=np.uint32)
    by_tile = {}
    for i, a in enumerate(loc):
        if a is not None:
            by_tile.setdefault(a[0], []).append((i, a[1], a[2]))
    for yi, year in enumerate(YEARS):
        print(f"  {var_dir} {year}", flush=True)
        for ti, pl in by_tile.items():
            fp = dc.tile_file(var_dir, year, tiles[ti]["tile_key"])
            if fp is None:
                continue
            fis = np.asarray([p[0] for p in pl], dtype=np.int32)
            rows = np.asarray([p[1] for p in pl], dtype=np.int32)
            cols = np.asarray([p[2] for p in pl], dtype=np.int32)
            cis = cidx[fis]
            with rasterio.open(fp) as src:
                nb = min(366, src.count)
                cube = src.read(out_dtype="float32")
            if kelvin_to_c:
                cube = cube - np.float32(273.15)
            vals = cube[:nb, rows, cols]
            ok = np.isfinite(vals)
            vals0 = np.where(ok, vals, 0.0)
            for d in range(nb):
                np.add.at(s[:, d, yi], cis, vals0[d])
                np.add.at(c[:, d, yi], cis, ok[d].astype(np.uint32))
    out = np.full((n_cells, 366, N_YEARS), np.nan, dtype=np.float32)
    m = c > 0
    out[m] = (s[m] / c[m]).astype(np.float32)
    return out


def stage_b(fine41, pix):
    keys = {k: i for i, k in enumerate(zip(np.round(pix["latitude"].to_numpy(float), 8),
                                           np.round(pix["longitude"].to_numpy(float), 8)))}
    cidx = np.asarray([keys[k] for k in zip(np.round(fine41["latitude_c"].to_numpy(float), 8),
                                            np.round(fine41["longitude_c"].to_numpy(float), 8))], dtype=np.int32)
    n = len(pix)
    lons, lats = fine41["longitude"].values, fine41["latitude"].values
    print("  annual T/P...", flush=True)
    at = dc.load_annual(lons, lats, YEARS, dc.ANNUAL_T_PATHS, "annual_t_")
    if np.nanmean(at) > 100:
        at = at - 273.15
    ap_ = dc.load_annual(lons, lats, YEARS, dc.ANNUAL_P_PATHS, "annual_p_")
    annual_t = np.full((n, N_YEARS), np.nan)
    annual_p = np.full((n, N_YEARS), np.nan)
    for ci in range(n):
        m = cidx == ci
        if m.any():
            annual_t[ci] = np.nanmean(at[m], axis=0)
            annual_p[ci] = np.nanmean(ap_[m], axis=0)
    tiles = dc.build_tile_index(2000)
    loc = dc.assign_pixels_to_tiles(lons, lats, tiles)
    print(f"  on climate tiles: {sum(a is not None for a in loc)} / {len(fine41)}", flush=True)
    daily_t = daily_to_cells(cidx, n, tiles, loc, "daily_t", True)
    daily_p = daily_to_cells(cidx, n, tiles, loc, "daily_p", False)
    eos = pix[EOS_COLS].to_numpy(float)
    return dict(years=np.asarray(YEARS), eos=eos, sos=pix[SOS_COLS].to_numpy(float), annual_t=annual_t,
                annual_p=annual_p, daily_t=daily_t, daily_p=daily_p, mean_eos=np.nanmean(eos, axis=1),
                latitude=pix["latitude"].to_numpy(float), longitude=pix["longitude"].to_numpy(float),
                n_fine_per_coarse=np.bincount(cidx, minlength=n).astype(np.int32),
                n_valid_years=np.full(n, N_YEARS, dtype=np.int32))


def stage_c(fine41, pix, clim, pre_dir):
    L = pd.read_csv(pre_dir / "all_pixels_fig2_preseason_lengths.csv")
    z2 = np.load(pre_dir / "forest_preseason_mean_eos_9m.npz")
    assert list(map(int, z2["years"])) == YEARS and np.allclose(L["latitude"].values, z2["latitude"])
    L_t = L["preseason_t_months"].to_numpy(float)
    L_p = L["preseason_p_months"].to_numpy(float)
    t_sel = np.full(z2["p_1m"].shape, np.nan, dtype=np.float32)
    p_sel = np.full(z2["p_1m"].shape, np.nan, dtype=np.float32)
    for m in range(1, 10):
        mt = np.isfinite(L_t) & (np.round(L_t).astype(int) == m)
        mp = np.isfinite(L_p) & (np.round(L_p).astype(int) == m)
        t_sel[mt] = z2[f"t_{m}m"][mt]
        p_sel[mp] = z2[f"p_{m}m"][mp]
    k2i = {k: i for i, k in enumerate(zip(np.round(L["latitude"], 5), np.round(L["longitude"], 5)))}
    idx = np.asarray([k2i.get(k, -1) for k in zip(np.round(fine41["latitude"], 5),
                                                    np.round(fine41["longitude"], 5))])
    ok = idx >= 0
    print(f"  matched {ok.sum()} / {len(fine41)} pixels to their Fig. 2 windows", flush=True)
    fine_tp = pd.DataFrame({"latitude": fine41.loc[ok, "latitude"].to_numpy(float),
                            "longitude": fine41.loc[ok, "longitude"].to_numpy(float),
                            "preseason_t_months": L_t[idx[ok]], "preseason_p_months": L_p[idx[ok]]})
    fine_tp = pd.concat([fine_tp, pd.DataFrame(t_sel[idx[ok]], columns=T_COLS),
                         pd.DataFrame(p_sel[idx[ok]], columns=P_COLS)], axis=1)
    agg = to_cells(fine_tp)
    agg["preseason_t_months"] = np.round(agg["preseason_t_months"]).astype("Int64")
    agg["preseason_p_months"] = np.round(agg["preseason_p_months"]).astype("Int64")
    agg["preseason_t_mean"] = agg[T_COLS].mean(axis=1, skipna=True)
    agg["preseason_p_mean"] = agg[P_COLS].mean(axis=1, skipna=True)
    left = pix[["latitude", "longitude"]].copy()
    left["_k"] = list(zip(np.round(left["latitude"], 8), np.round(left["longitude"], 8)))
    agg["_k"] = list(zip(np.round(agg["latitude"], 8), np.round(agg["longitude"], 8)))
    prep = left.merge(agg.drop(columns=["latitude", "longitude"]), on="_k", how="left").drop(columns=["_k"])
    mat = np.nanmean(clim["annual_t"], axis=1)
    mapa = np.nanmean(clim["annual_p"], axis=1)
    prep["mat"], prep["map"] = mat, mapa
    npz = dict(years=np.asarray(YEARS), latitude=prep["latitude"].to_numpy(float),
               longitude=prep["longitude"].to_numpy(float),
               preseason_t_months=prep["preseason_t_months"].to_numpy(float),
               preseason_p_months=prep["preseason_p_months"].to_numpy(float),
               preseason_t=prep[T_COLS].to_numpy(float), preseason_p=prep[P_COLS].to_numpy(float),
               preseason_t_mean=prep["preseason_t_mean"].to_numpy(float),
               preseason_p_mean=prep["preseason_p_mean"].to_numpy(float),
               mat=prep["mat"].to_numpy(float), map=prep["map"].to_numpy(float))
    return prep, npz


def stage_d(clim, npz):
    ok = (np.isfinite(clim["eos"]) & np.isfinite(clim["sos"]) & np.isfinite(npz["preseason_p"])
          & np.isfinite(npz["preseason_t"]) & np.isfinite(clim["daily_t"]).any(axis=1))
    cells = np.where(ok.sum(axis=1) >= MIN_EVAL_YEARS)[0]
    print(f"  cells evaluated: {len(cells)}", flush=True)
    return pd.DataFrame({"pixel": cells, "latitude": clim["latitude"][cells], "longitude": clim["longitude"][cells]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=dc.ROOT / "data/processed")
    ap.add_argument("--preseason", type=Path, default=dc.ROOT / "data/processed/preseason_cache")
    a = ap.parse_args()
    (a.out / "model_inputs").mkdir(parents=True, exist_ok=True)
    (a.out / "model_evaluation").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Stage A: GIMMS pixels -> cells", flush=True)
    fine41, pix = stage_a()
    print("Stage B: daily and annual climate", flush=True)
    clim = stage_b(fine41, pix)
    np.savez_compressed(a.out / "model_inputs/extract_coarse_from_fine41_clim_1982_2022.npz", **clim)
    print("Stage C: preseason T/P per cell", flush=True)
    prep, npz = stage_c(fine41, pix, clim, a.preseason)
    prep.to_csv(a.out / "model_inputs/siamg_preseason_p_coarse_from_fig2_L.csv", index=False)
    np.savez_compressed(a.out / "model_inputs/siamg_preseason_p_coarse_from_fig2_L.npz", **npz)
    print("Stage D: evaluated cells", flush=True)
    stage_d(clim, npz).to_csv(a.out / "model_evaluation/cells.csv", index=False)
    print(f"Saved to {a.out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
