"""Shared helpers for the polar maps (Fig. S2, S5-S8)."""
from pathlib import Path

import cartopy
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import geopandas as gpd
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import numpy as np
import rasterio as rs
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.colors import LinearSegmentedColormap
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box

ROOT = Path(__file__).resolve().parents[2]
# Natural Earth 110m coastline, land and countries
NE_DIR = ROOT / "data/raw/shapefiles/cartopy"
cartopy.config["pre_existing_data_dir"] = str(NE_DIR)
BASE_TIFF = ROOT / "data/raw/satellite_data/images/base-image/test.tif"
SI_OUT_DIR = ROOT / "figures/supplementary"

POLAR = ccrs.NorthPolarStereo()
PC = ccrs.PlateCarree()

# Blue -> cream -> red colormap
FIG1_COLORS = ["#0b3c68", "#165188", "#2066a8", "#4d91c4", "#8ec1da",
               "#fbebe1", "#f6d6c2", "#d47264", "#c14d48", "#ae282c"]
FIG1_CMAP = LinearSegmentedColormap.from_list("fig1_cmap", FIG1_COLORS)

# Font sizes
FS_GRID = 9.5     # graticule labels
FS_PANEL = 13     # bold panel letter
FS_TITLE = 12     # panel title after the letter
FS_CBAR = 10      # colorbar label
FS_CBAR_TICK = 9


# ----------------------------------------------------------------------------
# Axes decoration
# ----------------------------------------------------------------------------
def setup_polar_ax(ax, coast_lw=1.0):
    """Extent north of 30 N, coastlines and circular boundary."""
    ax.set_extent([-180, 180, 30, 90], PC)
    ax.coastlines(linewidth=coast_lw, color="black")
    theta = np.linspace(0, 2 * np.pi, 100)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + [0.5, 0.5]), transform=ax.transAxes)


def add_polar_gridlines(ax, skip_lons=(), fontsize=FS_GRID, alpha=0.7):
    """Dashed graticule with latitude and longitude labels."""
    gl = ax.gridlines(linewidth=0.5, color="gray", alpha=alpha, linestyle="--")
    gl.xlocator = mticker.FixedLocator(np.arange(-180, 181, 60))
    gl.ylocator = mticker.FixedLocator([30, 50, 70])
    lat_fmt, lon_fmt = LatitudeFormatter(), LongitudeFormatter()
    for lat in [30, 50, 70]:
        ax.text(180, lat + 5, lat_fmt(lat), transform=PC, ha="left", va="center",
                fontsize=fontsize, color="black")
    for lon in np.arange(-180, 181, 60):
        if lon == -180 or lon in skip_lons:
            continue
        label_lon, label_lat = lon, 25
        if lon in (-120, 120):
            label_lat = 23
        if lon == 0:
            label_lon, label_lat = 2, 29
        if lon == 180:
            label_lon = 178
        ax.text(label_lon, label_lat, lon_fmt(lon), transform=PC, ha="center",
                va="top", fontsize=fontsize, color="black")
    return gl


def polar_map(ax, skip_lons=(), fontsize=FS_GRID, coast_lw=1.0):
    setup_polar_ax(ax, coast_lw=coast_lw)
    add_polar_gridlines(ax, skip_lons=skip_lons, fontsize=fontsize)


def panel_label(ax, letter, title=None, x=0.0, y=1.02, fontsize=FS_PANEL,
                title_size=FS_TITLE):
    """Bold lowercase letter, optionally followed by ', title' in regular weight."""
    t = ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize,
                fontweight="bold", ha="left", va="bottom")
    if title:
        ax.annotate(f", {title}", xycoords=t, xy=(1, 0), va="bottom", ha="left",
                    fontsize=title_size)
    return t


def imshow_raster(ax, raster, setup, **kw):
    return ax.imshow(
        np.ma.masked_invalid(raster),
        extent=[setup["left"], setup["right"], setup["bottom"], setup["top"]],
        transform=PC, origin="upper", interpolation="nearest", **kw)


# ----------------------------------------------------------------------------
# Rasterisation
# ----------------------------------------------------------------------------
def polar_land_setup(tiff_path=BASE_TIFF, scale_factor_x=12.5, scale_factor_y=9.4):
    """Coarse lat/lon grid (1.25° x 0.94°) with a 110m admin-0 land mask."""
    with rs.open(tiff_path) as src:
        crs = src.crs
        left, bottom, right, top = src.bounds
        transform0 = src.transform
    px_x = transform0.a * scale_factor_x
    px_y = abs(transform0.e) * scale_factor_y
    width = int(np.ceil((right - left) / px_x))
    height = int(np.ceil((top - bottom) / px_y))
    transform = from_origin(left, top, px_x, px_y)

    ne_path = shpreader.natural_earth(resolution="110m", category="cultural",
                                      name="admin_0_countries")
    countries = gpd.read_file(ne_path)
    land_poly = countries.union_all()
    land_gdf = gpd.GeoDataFrame(geometry=[land_poly], crs="EPSG:4326").to_crs(crs)
    raster_bounds = box(left, bottom, right, top)
    land_gdf = gpd.clip(land_gdf, gpd.GeoDataFrame(geometry=[raster_bounds], crs=crs))
    land_mask = rasterize([(g, 1) for g in land_gdf.geometry], out_shape=(height, width),
                          transform=transform, fill=0, dtype="uint8")
    return dict(crs=crs, left=left, bottom=bottom, right=right, top=top,
                transform=transform, width=width, height=height, land_mask=land_mask)


def rasterize_values(df, value_col, setup):
    """Burn df[value_col] at (lon, lat) points into the setup grid, land-masked."""
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude),
                           crs=setup["crs"])
    raster_bounds = box(setup["left"], setup["bottom"], setup["right"], setup["top"])
    gdf = gdf[gdf.geometry.within(raster_bounds) & np.isfinite(gdf[value_col])]
    shapes = ((g, float(v)) for g, v in zip(gdf.geometry, gdf[value_col]))
    rast = rasterize(shapes=shapes, out_shape=(setup["height"], setup["width"]),
                     transform=setup["transform"], fill=np.nan, dtype="float32")
    return np.where(setup["land_mask"] == 1, rast, np.nan)


def save(fig, name):
    SI_OUT_DIR.mkdir(parents=True, exist_ok=True)
    fp = SI_OUT_DIR / name
    fig.savefig(fp, dpi=500, bbox_inches="tight")
    print("Saved", fp)
    return fp
