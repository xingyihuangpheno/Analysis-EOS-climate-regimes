#!/usr/bin/env python3
"""Future EOS (2025-2100) under SSP2-4.5 and SSP5-8.5 (Fig. 4b-c, Fig. S7-S8)."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import linregress

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_models as M  # noqa: E402

HERE = Path(__file__).resolve().parent
FUT = Path(os.environ.get("FUT_DATA", M.ROOT / "data/raw/cesm2"))
DEMO = M.ROOT / "data/raw/cesm2/cesm2_cells_demo.npz"
OUT = M.ROOT / "data/processed/projections"
YF = np.arange(2025, 2101)
EARLY = YF <= 2034                       # bias-correction reference period
FIRST, LAST = (YF >= 2026) & (YF <= 2030), YF >= 2096


def load_future(ssp, demo):
    """tas (C) and pr (mm/day) per cell, (cells, 366, 76), and the matching cell indices."""
    if demo:
        z = np.load(DEMO)
        return z["pixel"], z[f"{ssp}_tas"], z[f"{ssp}_pr"]
    c = pd.read_csv(FUT / "cells" / "cells.csv")
    cells = (c["pixel"] if "pixel" in c else c["cell"]).to_numpy()
    return cells, np.load(FUT / "cells" / f"{ssp}_tas.npy"), np.load(FUT / "cells" / f"{ssp}_pr.npy")


def project_sos(sos):
    ok = np.isfinite(sos)
    s, i, *_ = linregress(M.YEARS[ok], sos[ok])
    lo, hi = np.nanpercentile(sos[ok], [5, 95])
    return np.clip(s * YF + i, lo, hi)


def run_cell(p, Tf, Pf):
    v = M.valid_years(p)
    if len(v) < 10 or not np.isfinite(Tf).any() or not np.isfinite(Pf).any():
        return []
    end = np.nanmean(M.EOS[p, v])
    LP, LT = int(M.LP_DAYS[p]), int(M.LT_DAYS[p])
    if not (np.isfinite(end) and LP > 0 and LT > 0):
        return []
    Th, Ph = M.DAILY_T[p], M.DAILY_P[p]                                   # (366, 41); P in m/day
    # bias correction (per DOY, additive); future P mm/day -> m/day
    Tb = Tf + (np.nanmean(Th, 1) - np.nanmean(Tf[:, EARLY], 1))[:, None]
    cf = np.nanmean(Ph * 1000, 1) - np.nanmean(Pf[:, EARLY], 1)
    cf[~np.isfinite(cf)] = 0
    Pb = np.maximum(Pf + cf[:, None], 0) / 1000.0

    def window(a, L, f):
        e = int(round(end))
        return f(a[max(0, e - L):e, :], axis=0)

    Ph_pre, Th_pre = window(Ph, LP, np.nansum), window(Th, LT, np.nanmean)
    Pf_pre, Tf_pre = window(Pb, LP, np.nansum), window(Tb, LT, np.nanmean)

    def stats(x):
        s = np.nanstd(x[v])
        return np.nanmean(x[v]), (s if s > 1e-9 else 1.0)

    (mp, sp), (mt, st) = stats(Ph_pre), stats(Th_pre)
    dh = (Ph_pre - mp) / sp - (Th_pre - mt) / st
    md, sd = stats(dh)
    Dh = (dh - md) / sd
    Df = (((Pf_pre - mp) / sp - (Tf_pre - mt) / st) - md) / sd
    ms, ss = stats(M.SOS[p])
    dtr = M.pack(Th[:, v], M.LATS[p], (M.SOS[p][v] - ms) / ss, Dh[v], M.EOS[p, v])
    dfu = M.pack(Tb, M.LATS[p], (project_sos(M.SOS[p]) - ms) / ss, Df)
    rows = []
    for m in M.MODELS:
        r = M.fit(m, dtr)
        e = M.predict(m, r.x, dfu)
        nr = ~np.isfinite(e)
        e = np.where(nr, 366.0, e)
        rows.append(dict(pixel=p, latitude=M.LATS[p], longitude=M.LONS[p], region=M.region(p), model=m,
                         params=list(np.round(r.x, 4)), train_rmse=r.fun, not_reached=int(nr.sum()),
                         delay=e[LAST].mean() - e[FIRST].mean(), **{f"y{y}": x for y, x in zip(YF, e)}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="20 bundled cells (data/raw/cesm2/cesm2_cells_demo.npz)")
    ap.add_argument("--njobs", type=int, default=int(os.environ.get("NJOBS", -1)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for ssp in ["ssp245", "ssp585"]:
        t0 = time.time()
        cells, TF, PF = load_future(ssp, a.demo)
        out = Parallel(n_jobs=a.njobs)(delayed(run_cell)(p, TF[i], PF[i]) for i, p in enumerate(cells))
        df = pd.DataFrame([r for x in out for r in x])
        fp = OUT / f"eos_{ssp}_2025_2100{'_demo' if a.demo else ''}.csv"
        df.to_csv(fp, index=False)
        print(f"saved {fp} ({df.pixel.nunique()} cells, {time.time() - t0:.0f} s)")
        print(df.groupby(["region", "model"]).delay.mean().round(1).unstack())


if __name__ == "__main__":
    main()
