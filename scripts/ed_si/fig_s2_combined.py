#!/usr/bin/env python3
"""Fig. S2: distribution of forest pixels and sites."""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import rasterio as rs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from rasterio.features import rasterize
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _map_common as mc  # noqa: E402

ROOT = mc.ROOT
DATA = ROOT / "data/raw"
BASE_TIFF = mc.BASE_TIFF
GIMMS_DIR = DATA / "satellite_data/images/PKU-GIMMS/phenology"
GIMMS_PATTERN = "GIMMS_Phenology_SnowFilter_Forest1114_{year}.tif"
YEARS_GIMMS = list(range(1982, 2023))
VEG_FP = DATA / "veg_class_data/tables/veg_class.csv"
CLIM = DATA / "climate_data/tables/climate_data"
T_PATHS = [CLIM / "temp/temp-1982-1999.csv", CLIM / "temp/temp-2000-2024.csv"]
P_PATHS = [CLIM / "prcp/prcp-1982-1999.csv", CLIM / "prcp/prcp-2000-2024.csv"]
LAND_110M = mc.NE_DIR / "shapefiles/natural_earth/physical/ne_110m_land.shp"

REGION_COLORS = ["#4d91c4", "#d47264", "gray"]
REGION_LABELS = ["Cold-dry", "Hot-dry", "Wet"]
VEG_COLORS = ["#54a708", "#78d203", "#009900"]
VEG_LABELS = ["DNF", "DBF", "MF"]
VEG_CODES = [12, 13, 14]

FS_INSET = 9


# ============================================================================
# Panel a data
# ============================================================================
def load_gimms_eos(df):
    """Sample GIMMS snow-filter SOS/EOS at each pixel for every year."""
    coords = list(zip(df["longitude"].values, df["latitude"].values))
    n = len(coords)
    with rs.open(GIMMS_DIR / GIMMS_PATTERN.format(year=YEARS_GIMMS[0])) as src:
        transform, height, width = src.transform, src.height, src.width
    rows = np.empty(n, dtype=np.int32)
    cols = np.empty(n, dtype=np.int32)
    for i, (lon, lat) in enumerate(coords):
        rows[i], cols[i] = rs.transform.rowcol(transform, lon, lat)
    ok = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    new = {}
    for year in YEARS_GIMMS:
        fp = GIMMS_DIR / GIMMS_PATTERN.format(year=year)
        sos = np.full(n, np.nan, dtype=np.float32)
        eos = np.full(n, np.nan, dtype=np.float32)
        if fp.exists():
            with rs.open(fp) as src:
                sos_b, eos_b = src.read(1), src.read(2)
            sos[ok] = sos_b[rows[ok], cols[ok]]
            eos[ok] = eos_b[rows[ok], cols[ok]]
            sos[~np.isfinite(sos)] = np.nan
            eos[~np.isfinite(eos)] = np.nan
        else:
            print("  missing phenology file:", fp)
        new[f"sos_{year}"] = sos
        new[f"eos_{year}"] = eos
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(new)], axis=1)


def load_annual_climate(lons, lats, years):
    """Annual T and P for the given coordinates (matched on coordinates rounded to 5 decimals)."""
    years = set(int(y) for y in years)
    coords = pd.DataFrame({"longitude": lons, "latitude": lats})
    coords["_klon"] = np.round(coords["longitude"], 5)
    coords["_klat"] = np.round(coords["latitude"], 5)
    keys = coords[["_klon", "_klat"]].drop_duplicates()

    def load_chunked(paths, prefix):
        hits = []
        for fp in paths:
            cols = pd.read_csv(fp, nrows=0).columns
            ycols = [c for c in cols if c.startswith(prefix) and int(c.split("_")[-1]) in years]
            if not ycols:
                continue
            for chunk in pd.read_csv(fp, usecols=["longitude", "latitude"] + ycols,
                                     chunksize=500_000):
                chunk["_klon"] = np.round(chunk["longitude"], 5)
                chunk["_klat"] = np.round(chunk["latitude"], 5)
                sub = chunk.merge(keys, on=["_klon", "_klat"], how="inner")
                if len(sub):
                    hits.append(sub)
            print(f"    read {fp.name}", flush=True)
        df = pd.concat(hits, ignore_index=True)
        ycols = [c for c in df.columns if c.startswith(prefix)]
        df = df.groupby(["_klon", "_klat"], as_index=False)[ycols].first()
        return coords[["_klon", "_klat"]].merge(df, on=["_klon", "_klat"], how="left")

    print("  loading annual T from climate tables...", flush=True)
    tdf = load_chunked(T_PATHS, "annual_t_")
    print("  loading annual P from climate tables...", flush=True)
    pdf = load_chunked(P_PATHS, "annual_p_")
    out = coords[["longitude", "latitude"]].copy()
    tcols = {c: tdf[c].values for c in tdf.columns if c.startswith("annual_t_")}
    pcols = {c: pdf[c].values for c in pdf.columns if c.startswith("annual_p_")}
    return pd.concat([out, pd.DataFrame({**tcols, **pcols})], axis=1)


def load_region_pixels():
    veg = pd.read_csv(VEG_FP)
    forest = veg[veg["veg_class"].isin([12, 13, 14])].copy()
    clim = load_annual_climate(forest["longitude"].values, forest["latitude"].values,
                               YEARS_GIMMS)
    df = forest.merge(clim, on=["longitude", "latitude"], how="inner")
    df = load_gimms_eos(df)
    t_cols = [c for c in df.columns if c.startswith("annual_t_")]
    p_cols = [c for c in df.columns if c.startswith("annual_p_")]
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    df[t_cols] = df[t_cols] - 273.5
    df["annual_t"] = df[t_cols].mean(axis=1)
    df["annual_p"] = df[p_cols].mean(axis=1)
    df["eos"] = df[eos_cols].mean(axis=1)
    df = df[df["eos"].notna()].copy()
    print(f"  pixels with EOS: {len(df)}")
    df = df[(df["annual_t"] >= -20) & (df["annual_t"] <= 20) &
            (df["annual_p"] >= 0) & (df["annual_p"] <= 4)]
    df = df[["longitude", "latitude", "veg_class", "annual_t", "annual_p", "eos"]].copy()
    return df


# ============================================================================
# Rasterisation on the native base grid with the 110m physical land mask

# ============================================================================
def base_grid():
    with rs.open(BASE_TIFF) as src:
        return dict(transform=src.transform, width=src.width, height=src.height, crs=src.crs)


def rasterize_classes(df, value_col, g):
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude),
                           crs=g["crs"])
    left, bottom, right, top = rs.transform.array_bounds(g["height"], g["width"], g["transform"])
    rb = box(left, bottom, right, top)
    gdf = gdf[gdf.geometry.within(rb)]
    print(f"  points inside raster bounds: {len(gdf)}")
    rast = rasterize(((geom, v) for geom, v in zip(gdf.geometry, gdf[value_col])),
                     out_shape=(g["height"], g["width"]), transform=g["transform"],
                     fill=np.nan, dtype="float32")
    land = gpd.read_file(LAND_110M).to_crs(g["crs"])
    land = gpd.clip(land, gpd.GeoDataFrame(geometry=[rb], crs=g["crs"]))
    land_mask = rasterize([(geom, 1) for geom in land.geometry],
                          out_shape=(g["height"], g["width"]), transform=g["transform"],
                          fill=0, dtype="uint8")
    rast = np.where(land_mask == 1, rast, np.nan)
    print("  pixels after land mask:", int(np.count_nonzero(~np.isnan(rast))))
    return rast, (left, right, bottom, top)


def draw_inset_bars(ax, percentages, colors, labels, yticks=None):
    ax_bar = ax.inset_axes([-0.01, -0.02, 0.44, 0.32])
    bars = ax_bar.bar(range(3), percentages, color=colors)
    ax_bar.set_xticks(range(3))
    ax_bar.set_xticklabels(labels, rotation=45, ha="right", fontsize=FS_INSET)
    ax_bar.set_ylabel("Percentage (%)", fontsize=FS_INSET)
    ax_bar.set_ylim(0, max(percentages) * 1.2)
    ax_bar.tick_params(axis="y", labelsize=7)
    if yticks is not None:
        ax_bar.set_yticks(yticks)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    for bar, pct in zip(bars, percentages):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{pct:.1f}",
                    ha="center", va="bottom", fontsize=FS_INSET)
    return ax_bar


def draw_regions(ax, df, g):
    cond = [(df["annual_t"] < 7.25) & (df["annual_p"] < 1.0),
            (df["annual_t"] >= 7.25) & (df["annual_p"] < 1.0),
            (df["annual_p"] >= 1.0)]
    df = df.copy()
    df["class"] = np.select(cond, [0, 1, 2], default=-1)
    rast, ext = rasterize_classes(df, "class", g)
    mc.polar_map(ax, skip_lons=(-60,))
    masked = np.ma.masked_where(rast == -1, rast)
    ax.imshow(masked, cmap=ListedColormap(REGION_COLORS), extent=ext, transform=mc.PC,
              origin="upper", interpolation="nearest")
    valid = rast[rast != -1]
    valid = valid[~np.isnan(valid)].astype(np.int64)
    counts = np.bincount(valid, minlength=3)
    pct = counts / counts.sum() * 100
    print("  region %:", dict(zip(REGION_LABELS, np.round(pct, 1))))
    draw_inset_bars(ax, pct, REGION_COLORS, REGION_LABELS, yticks=[0, 20, 40, 60])


def draw_veg(ax, g):
    veg = pd.read_csv(VEG_FP)
    veg = veg[veg["veg_class"].isin(VEG_CODES)].copy()
    rast, ext = rasterize_classes(veg, "veg_class", g)
    mc.polar_map(ax, skip_lons=(-60,))
    cmap = ListedColormap(VEG_COLORS)
    ax.imshow(np.ma.masked_invalid(rast), cmap=cmap,
              norm=BoundaryNorm([11.5, 12.5, 13.5, 14.5], cmap.N), extent=ext,
              transform=mc.PC, origin="upper", interpolation="nearest")
    valid = rast[~np.isnan(rast)]
    counts = np.array([(valid == v).sum() for v in VEG_CODES])
    pct = counts / counts.sum() * 100
    print("  veg %:", dict(zip(VEG_LABELS, np.round(pct, 1))))
    draw_inset_bars(ax, pct, VEG_COLORS, VEG_LABELS, yticks=[0, 20, 40, 60])


# ============================================================================
# Panel c
# ============================================================================
def long_term_mean(df):
    eos_cols = [c for c in df.columns if c.startswith("eos_")]
    t_map = {int(c.split("_")[2]): c for c in df.columns if c.startswith("annual_t_")}
    p_map = {int(c.split("_")[2]): c for c in df.columns if c.startswith("annual_p_")}
    eos_years = [int(c.split("_")[1]) for c in eos_cols]
    lt_t, lt_p, lt_eos = [], [], []
    for _, row in df.iterrows():
        e, t, p = [], [], []
        for year, ec in zip(eos_years, eos_cols):
            if pd.notna(row[ec]):
                e.append(row[ec])
                if year in t_map:
                    t.append(row[t_map[year]])
                if year in p_map:
                    p.append(row[p_map[year]])
        lt_eos.append(np.nanmean(e) if e else np.nan)
        lt_t.append(np.nanmean(t) if t else np.nan)
        lt_p.append(np.nanmean(p) if p else np.nan)
    df = df.copy()
    df["longterm_eos"] = lt_eos
    df["longterm_annual_t"] = np.array(lt_t) - 273.5
    df["longterm_annual_p"] = lt_p
    return df[df["longterm_eos"] > 200]


def load_sites():
    pc = pd.read_csv(DATA / "phenocam_data/tables/phenocam.csv")
    ec = [c for c in pc.columns if c.startswith("eos_")]
    pc[ec] = pc[ec].where(pc[ec] >= 200)
    pc = pc[pc["veg_type"].isin(["EN", "DB", "DN"])]
    pc = pc[pc["latitude"] >= 30]
    fx = pd.read_csv(DATA / "flux_data/tables/flux_50.csv")
    ec = [c for c in fx.columns if c.startswith("eos_")]
    fx[ec] = fx[ec].where(fx[ec] >= 200)
    fx = fx[fx["latitude"] >= 30]
    return long_term_mean(pc), long_term_mean(fx)


def draw_sites(ax, df_pc, df_fx):
    mc.polar_map(ax, coast_lw=0.8)
    eos_cmap = LinearSegmentedColormap.from_list(
        "eos_cmap", ["#0b3c68", "#165188", "#4d91c4", "#8ec1da",
                     "#fbebe1", "#f6d6c2", "#d47264", "#ae282c"])
    bins = [0, 500, 1000, 1500, 2000]
    labels = ["0–500", "500–1000", "1000–1500", "1500–2000"]
    size_map = {"0–500": 5, "500–1000": 15, "1000–1500": 25, "1500–2000": 35}
    for df, marker in ((df_pc, "o"), (df_fx, "D")):
        df = df.copy()
        df["precip_class"] = pd.cut(df["longterm_annual_p"] * 1000, bins=bins,
                                    labels=labels, include_lowest=True)
        for lab in labels:
            sub = df[df["precip_class"] == lab]
            if sub.empty:
                continue
            ax.scatter(sub["longitude"], sub["latitude"], c=sub["longterm_eos"],
                       s=size_map[lab], cmap=eos_cmap, vmin=245, vmax=305,
                       edgecolors="black", linewidths=0.3, transform=mc.PC, alpha=0.9,
                       marker=marker)
    print(f"  PhenoCam sites: {len(df_pc)}, FLUXNET sites: {len(df_fx)}")
    spruce_color = eos_cmap(mcolors.Normalize(vmin=245, vmax=305)(306))
    ax.scatter(-93.4541, 47.5049, marker="^", s=100, color=spruce_color, edgecolor="black",
               linewidth=1, transform=mc.PC, zorder=10)

    handles = [ax.scatter([], [], s=size_map[lab], marker=mk, facecolors="gray",
                          edgecolors="black", alpha=0.8, label=f"{lab} mm/yr")
               for mk in ("o", "D") for lab in labels]
    leg = ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                    ncol=2, fontsize=9, frameon=True, columnspacing=2.5)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")


# ============================================================================
# Panel d
# ============================================================================
def load_pep_sites():
    raw = pd.read_csv(DATA / "pep725_data/tables/pep725_revised_06052026.csv")
    raw = raw[raw["species"] != "Fagus"].copy()
    eos_cols = [c for c in raw.columns if c.startswith("eos_") and c != "eos_code"]
    t_cols = [c for c in raw.columns if c.startswith("annual_t_")]
    p_cols = [c for c in raw.columns if c.startswith("annual_p_")]
    d_eos = raw.melt(id_vars=["PEP_ID", "species", "latitude", "longitude"],
                     value_vars=eos_cols, var_name="Year", value_name="EOS")
    d_eos["Year"] = d_eos["Year"].str.replace("eos_", "").astype(int)
    d_t = raw.melt(id_vars=["PEP_ID", "species"], value_vars=t_cols, var_name="Year",
                   value_name="Annual_Temp")
    d_t["Year"] = d_t["Year"].str.replace("annual_t_", "").astype(int)
    d_p = raw.melt(id_vars=["PEP_ID", "species"], value_vars=p_cols, var_name="Year",
                   value_name="Annual_Precip")
    d_p["Year"] = d_p["Year"].str.replace("annual_p_", "").astype(int)
    merged = d_eos.merge(d_t, on=["PEP_ID", "species", "Year"])
    merged = merged.merge(d_p, on=["PEP_ID", "species", "Year"])
    merged = merged.dropna(subset=["EOS", "Annual_Temp", "Annual_Precip"])
    if merged["Annual_Temp"].mean() > 200:
        merged["Annual_Temp"] = merged["Annual_Temp"] - 273.15

    TMIN, TMAX, PTH = 5.0, 12.0, 1.0
    X_START = 8.0  # first MAT bin analysed in Fig. 1b and S3 (°C)
    clean = (merged.groupby(["PEP_ID", "species"])
             .agg({"EOS": "mean", "Annual_Temp": "mean", "Annual_Precip": "mean",
                   "latitude": "first", "longitude": "first"})
             .reset_index()
             .rename(columns={"EOS": "mean_EOS", "Annual_Temp": "mean_Temp",
                              "Annual_Precip": "mean_Precip"}))
    clean = clean[(clean["mean_Temp"] >= TMIN) & (clean["mean_Temp"] <= TMAX)].copy()
    edges = np.arange(TMIN, TMAX + 0.5, 0.5)
    blabels = [f"{edges[i]:.1f}" for i in range(len(edges) - 1)]
    clean["Temp_Bin"] = pd.cut(clean["mean_Temp"], bins=edges, labels=blabels,
                               include_lowest=True)
    clean = clean.dropna(subset=["Temp_Bin"])
    clean["Precip_Group"] = np.where(clean["mean_Precip"] <= PTH, "Dry regions", "Wet regions")
    chunks = [g if len(g) >= 10 else g.iloc[0:0]
              for _, g in clean.groupby(["Precip_Group", "Temp_Bin"], observed=False)]
    trimmed = pd.concat(chunks, ignore_index=True)
    trimmed = trimmed[trimmed["Temp_Bin"].astype(float) >= X_START]
    rows = []
    for pep_id, g in trimmed.groupby("PEP_ID"):
        rows.append({"PEP_ID": pep_id, "latitude": g["latitude"].mean(),
                     "longitude": g["longitude"].mean(),
                     "Precip_Group": "Dry regions" if (g["Precip_Group"] == "Dry regions").any()
                     else "Wet regions",
                     "mean_EOS": g["mean_EOS"].mean()})
    sites = pd.DataFrame(rows)
    print(f"  PEP725 sites: {len(sites)}", sites["Precip_Group"].value_counts().to_dict())
    return sites


def draw_pep(ax, sites):
    ax.set_extent([-12, 35, 36, 72], crs=mc.PC)
    ext = box(-12, 36, 35, 72)
    shp = DATA / "shapefiles"
    land = gpd.read_file(shp / "ne_10m_land.shp")
    land = land[land.intersects(ext)].clip(ext)
    ax.add_geometries(land.geometry, crs=mc.PC, facecolor="#f2f2f2", edgecolor="none", zorder=1)
    borders = gpd.read_file(shp / "ne_10m_admin_0_boundary_lines_land.shp")
    borders = borders[borders.intersects(ext)]
    ax.add_geometries(borders.geometry, crs=mc.PC, facecolor="none", edgecolor="#888888",
                      linewidth=0.35, zorder=2)
    coast = gpd.read_file(shp / "ne_10m_coastline.shp")
    coast = coast[coast.intersects(ext)]
    ax.add_geometries(coast.geometry, crs=mc.PC, facecolor="none", edgecolor="black",
                      linewidth=0.55, zorder=3)

    style = {"Dry regions": dict(c="#e03c31", s=3, alpha=0.35, zorder=5),
             "Wet regions": dict(c="gray", s=3, alpha=0.55, zorder=6)}
    rng = np.random.default_rng(0)
    jit = 0.12
    for grp, kw in style.items():
        sub = sites[sites["Precip_Group"] == grp]
        if sub.empty:
            continue
        lon = sub["longitude"].to_numpy(float) + rng.uniform(-jit, jit, len(sub))
        lat = sub["latitude"].to_numpy(float) + rng.uniform(-jit, jit, len(sub))
        ax.scatter(lon, lat, c=kw["c"], marker="o", s=kw["s"], alpha=kw["alpha"],
                   edgecolors="none", transform=mc.PC, zorder=kw["zorder"])

    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="gray", alpha=0.5,
                      linestyle="--", x_inline=False, y_inline=False)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": mc.FS_GRID}
    gl.ylabel_style = {"size": mc.FS_GRID}
    gl.xlocator = mticker.FixedLocator(np.arange(-10, 40, 10))
    gl.ylocator = mticker.FixedLocator(np.arange(40, 75, 10))
    gl.xformatter = LongitudeFormatter()
    gl.yformatter = LatitudeFormatter()

    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#e03c31",
                      markersize=10, label="Dry regions"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor="gray",
                      markersize=10, label="Wet regions")]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=12, frameon=True,
                    handletextpad=0.5, borderpad=0.6)
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_edgecolor("none")
    leg.get_frame().set_alpha(0.92)
    leg.set_zorder(10)


# ============================================================================
def main():
    t0 = time.time()
    print("Panel a data ...")
    df_reg = load_region_pixels()
    print(f"  ({time.time() - t0:.0f} s)")
    df_pc, df_fx = load_sites()
    pep = load_pep_sites()
    g = base_grid()

    W, H = 12.0, 13.3
    fig = plt.figure(figsize=(W, H))
    m = 5.0

    def add(x, y, w, h, proj):
        return fig.add_axes([x / W, y / H, w / W, h / H], projection=proj)

    ax_a = add(0.6, 7.7, m, m, mc.POLAR)
    ax_b = add(6.7, 7.7, m, m, mc.POLAR)
    ax_c = add(0.6, 1.25, m, m, mc.POLAR)
    dw, dh = 5.5, 5.5 * 36 / 47
    ax_d = add(6.55, 1.25 + (m - dh) / 2 + 0.1, dw, dh, ccrs.PlateCarree())

    print("Panel a ...")
    draw_regions(ax_a, df_reg, g)
    print("Panel b ...")
    draw_veg(ax_b, g)
    print("Panel c ...")
    draw_sites(ax_c, df_pc, df_fx)
    print("Panel d ...")
    draw_pep(ax_d, pep)

    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        mc.panel_label(ax, letter, x=-0.08, y=1.07)
    # panel d letter: same column as b, same height as c
    fig.text((6.7 - 0.08 * m) / W, (1.25 + 1.07 * m) / H, "d",
             fontsize=mc.FS_PANEL, fontweight="bold", ha="left", va="bottom")

    mc.save(fig, "Fig_S2.png")
    print(f"Done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
