#!/usr/bin/env python3
"""Extract CESM2 daily tas and pr (SSP2-4.5, SSP5-8.5, 2025-2100) for the 2,093 analysed cells."""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_models as M  # noqa: E402

FUT = Path(os.environ.get("FUT_DATA", Path(__file__).resolve().parents[2] / "data/raw/cesm2"))
YF = np.arange(2025, 2101)
VARS = {"tas": (1.0, -273.15), "pr": (86400.0, 0.0)}      # K -> C, kg m-2 s-1 -> mm/day


def extract(files, var, cells):
    scale, offset = VARS[var]
    out = np.full((len(cells), 366, len(YF)), np.nan, np.float32)
    clat, clon = M.LATS[cells], M.LONS[cells] % 360.0
    for f in files:                                    # read each decade file once, then index the cells
        ds = xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))
        la, lo = ds.lat.values, ds.lon.values
        il = np.abs(la[None, :] - clat[:, None]).argmin(1)
        jl = np.abs(lo[None, :] - clon[:, None]).argmin(1)
        assert np.abs(la[il] - clat).max() < 0.01 and np.abs(lo[jl] - clon).max() < 0.01, "cell not on CESM2 grid"
        i0 = il.min()
        block = ds[var].isel(lat=slice(i0, il.max() + 1)).values          # (time, lat band, lon)
        x = block[:, il - i0, jl] * scale + offset                       # (time, cells)
        yr = np.array([t.year for t in ds.time.values])
        doy = np.array([t.dayofyr for t in ds.time.values])
        k = (yr >= 2025) & (yr <= 2100)
        out[:, doy[k] - 1, yr[k] - 2025] = x[k].T
        print(f"    {os.path.basename(f)}", flush=True)
        ds.close()
    return out, la[il], np.where(lo[jl] > 180, lo[jl] - 360, lo[jl])


def main():
    cells = M.cells()
    (FUT / "cells").mkdir(parents=True, exist_ok=True)
    for ssp in ["ssp245", "ssp585"]:
        for var in VARS:
            fp = FUT / "cells" / f"{ssp}_{var}.npy"
            if fp.exists():
                print("exists", fp)
                continue
            files = sorted(glob.glob(str(FUT / ssp / var / f"{var}_day_CESM2_{ssp}_*.nc")))
            assert len(files) == 8, f"expected 8 decade files in {FUT / ssp / var}, found {len(files)}"
            print(f"== {ssp} {var}", flush=True)
            a, glat, glon = extract(files, var, cells)
            np.save(fp, a)
            pd.DataFrame(dict(pixel=cells, latitude=M.LATS[cells], longitude=M.LONS[cells],
                              cesm2_lat=glat, cesm2_lon=glon)).to_csv(FUT / "cells" / "cells.csv", index=False)
            print(f"   saved {fp}", flush=True)


if __name__ == "__main__":
    main()
