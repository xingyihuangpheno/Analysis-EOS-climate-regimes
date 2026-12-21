"""Shared readers for build_preseason.py and build_model_inputs.py."""
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
CLIMATE_ROOT = RAW / "climate_data/images/daily_climate-1982-2024"
PHENO_DIR = RAW / "satellite_data/images/PKU-GIMMS/phenology"
PHENO_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"
VEG_FP = RAW / "veg_class_data/tables/veg_class.csv"
ANNUAL_T_PATHS = [RAW / "climate_data/tables/climate_data/temp/temp-1982-1999.csv",
                  RAW / "climate_data/tables/climate_data/temp/temp-2000-2024.csv"]
ANNUAL_P_PATHS = [RAW / "climate_data/tables/climate_data/prcp/prcp-1982-1999.csv",
                  RAW / "climate_data/tables/climate_data/prcp/prcp-2000-2024.csv"]
YEARS = list(range(1982, 2023))


def load_gimms_sos_eos(df, years=YEARS):
    """Add sos_<year> and eos_<year> columns sampled at each row's longitude/latitude."""
    n = len(df)
    sample = next(y for y in years if (PHENO_DIR / PHENO_PATTERN.format(year=y)).exists())
    with rasterio.open(PHENO_DIR / PHENO_PATTERN.format(year=sample)) as src:
        transform, height, width = src.transform, src.height, src.width
    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    for i, (lon, lat) in enumerate(zip(df["longitude"].values, df["latitude"].values)):
        rows[i], cols[i] = rowcol(transform, lon, lat)
    valid = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    new = {}
    for year in years:
        fp = PHENO_DIR / PHENO_PATTERN.format(year=year)
        sos = np.full(n, np.nan, dtype=np.float32)
        eos = np.full(n, np.nan, dtype=np.float32)
        if fp.exists():
            with rasterio.open(fp) as src:
                sos_band, eos_band = src.read(1), src.read(2)
            sos[valid] = sos_band[rows[valid], cols[valid]]
            eos[valid] = eos_band[rows[valid], cols[valid]]
            sos[~np.isfinite(sos)] = np.nan
            eos[~np.isfinite(eos)] = np.nan
        else:
            print(f"  missing phenology file: {fp}", flush=True)
        new[f"sos_{year}"] = sos
        new[f"eos_{year}"] = eos
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(new)], axis=1)


def load_annual(lons, lats, years, paths, prefix):
    """(n, years) array of annual values from the climate tables, matched on coordinates rounded to 5 decimals."""
    key = set(zip(np.round(lons, 5), np.round(lats, 5)))
    year_set = set(int(y) for y in years)
    coords = pd.DataFrame({"_k": list(zip(np.round(lons, 5), np.round(lats, 5)))})
    hits = []
    for fp in paths:
        ycols = [c for c in pd.read_csv(fp, nrows=0).columns
                 if c.startswith(prefix) and int(c.split("_")[-1]) in year_set]
        if not ycols:
            continue
        for chunk in pd.read_csv(fp, usecols=["longitude", "latitude"] + ycols, chunksize=200_000):
            mask = [(round(lo, 5), round(la, 5)) in key for lo, la in zip(chunk["longitude"], chunk["latitude"])]
            sub = chunk.loc[mask]
            if len(sub):
                hits.append(sub)
    if not hits:
        return np.full((len(lons), len(years)), np.nan)
    df = pd.concat(hits, ignore_index=True)
    df["_k"] = list(zip(np.round(df["longitude"], 5), np.round(df["latitude"], 5)))
    ycols = [c for c in df.columns if c.startswith(prefix)]
    m = coords.merge(df.groupby("_k", as_index=False)[ycols].first(), on="_k", how="left")
    return np.column_stack([m[f"{prefix}{y}"].to_numpy() if f"{prefix}{y}" in m.columns
                            else np.full(len(m), np.nan) for y in years]).astype(float)


def build_tile_index(year=2000):
    tiles = []
    for fp in sorted(glob.glob(str(CLIMATE_ROOT / "daily_t" / f"daily_t_{year}" / "*.tif"))):
        with rasterio.open(fp) as src:
            tiles.append({"bounds": src.bounds, "transform": src.transform, "height": src.height,
                          "width": src.width, "tile_key": os.path.basename(fp).split(str(year), 1)[1]})
    if not tiles:
        raise FileNotFoundError(f"no daily climate tiles under {CLIMATE_ROOT}")
    return tiles


def assign_pixels_to_tiles(lons, lats, tiles):
    """(tile index, row, col) for each pixel, taking the first tile in sorted order that contains it."""
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)
    out = [None] * len(lons)
    for i, t in enumerate(tiles):
        b = t["bounds"]
        for idx in np.where((lons >= b.left) & (lons <= b.right) & (lats >= b.bottom) & (lats <= b.top))[0]:
            if out[idx] is None:
                r, c = rowcol(t["transform"], lons[idx], lats[idx])
                if 0 <= r < t["height"] and 0 <= c < t["width"]:
                    out[idx] = (i, int(r), int(c))
    return out


def tile_file(var_dir, year, tile_key):
    fp = CLIMATE_ROOT / var_dir / f"{var_dir}_{year}" / f"{var_dir}_{year}{tile_key}"
    return fp if fp.exists() else None
