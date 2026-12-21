"""Autumn phenology (EOS) models used in Fig. 4 and Fig. S5-S8: CDD, CDDTP, SIAM, SIAMTP."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import dual_annealing

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/model_inputs"
CACHE_DIR = ROOT / "data/processed/model_evaluation"

YEARS = np.arange(1982, 2023)
CHILL_START_DOY = 173          # accumulation starts on DOY 174
SEED, MAXITER = 42, 100

MODELS = ["CDD", "CDDTP", "SIAM", "SIAMTP"]
BASE = {"CDD": "CDD", "CDDTP": "CDD", "SIAM": "SIAM", "SIAMTP": "SIAM"}
BOUNDS = {
    "CDD": [(0, 25), (0, 2500)],
    "SIAM": [(0, 25), (8, 16), (0.1, 3000), (-30, 30)],
}
BOUNDS["CDDTP"] = BOUNDS["CDD"] + [(-0.3, 0.3)]
BOUNDS["SIAMTP"] = BOUNDS["SIAM"] + [(-0.3, 0.3)]

# ---------------------------------------------------------------------------- data
_z = np.load(DATA_DIR / "extract_coarse_from_fine41_clim_1982_2022.npz")
EOS, SOS = _z["eos"], _z["sos"]
DAILY_T, DAILY_P = _z["daily_t"], _z["daily_p"]          # (cells, 366, 41); P in m/day
LATS, LONS = _z["latitude"], _z["longitude"]
_zp = np.load(DATA_DIR / "siamg_preseason_p_coarse_from_fig2_L.npz")
P_PRE, T_PRE = _zp["preseason_p"], _zp["preseason_t"]   # (cells, 41)
LP_DAYS = (_zp["preseason_p_months"] * 30).astype(float)
LT_DAYS = (_zp["preseason_t_months"] * 30).astype(float)
MAT, MAP_MM = _zp["mat"], _zp["map"] * 1000.0


def cells():
    return pd.read_csv(CACHE_DIR / "cells.csv").pixel.to_numpy()


def region(p):
    """Climate regime of a cell (Fig. 1 split): wet MAP >= 1000 mm, else hot-dry MAT >= 7.25 C, else cold-dry."""
    return "wet" if MAP_MM[p] >= 1000 else ("hot-dry" if MAT[p] >= 7.25 else "cold-dry")


def day_length(doy, lat):
    """Day length (h), CBM model (Forsythe et al. 1995)."""
    lat = np.deg2rad(lat)
    P = np.arcsin(0.39795 * np.cos(0.2163108 + 2 * np.arctan(0.9671396 * np.tan(0.00860 * (np.asarray(doy) - 186)))))
    arg = (np.sin(np.deg2rad(0.8333)) + np.sin(lat) * np.sin(P)) / (np.cos(lat) * np.cos(P))
    return 24 - (24 / np.pi) * np.arccos(np.clip(arg, -1.0, 1.0))


def valid_years(p):
    ok = (np.isfinite(EOS[p]) & np.isfinite(SOS[p]) & np.isfinite(P_PRE[p]) & np.isfinite(T_PRE[p])
          & np.isfinite(DAILY_T[p]).any(axis=0))
    return np.where(ok)[0]


def zscore(x, idx):
    """Standardize x with the mean and SD of x[idx] (SD 1 if degenerate)."""
    m, s = np.nanmean(x[idx]), np.nanstd(x[idx])
    return (x - m) / (1.0 if (not np.isfinite(s) or s < 1e-9) else s)


def pt_index(P, T, idx):
    """D = z(z(P) - z(T)) with all z-scores from the years idx."""
    pz, tz = zscore(P, idx), zscore(T, idx)
    return zscore(pz - tz, idx)


def pack(T, lat, S, D, obs=None):
    """Model input for one cell: T (days x years, C), standardized SOS and P - T index per year."""
    t = np.array(T, float)
    t[~np.isfinite(t)] = 999.0
    H = np.asarray(day_length(np.arange(1, t.shape[0] + 1, dtype=float), lat), float)[:, None]
    return dict(T=t, H=H, S=np.asarray(S, float), D=np.asarray(D, float), O=obs)


def predict(model, x, d):
    """Predicted EOS (DOY) per year; NaN where the threshold is never reached."""
    T = d["T"]
    if BASE[model] == "CDD":
        rate = np.maximum(x[0] - T, 0.0)
        q = np.full(T.shape[1], x[1])
        n = 2
    else:
        rate = np.maximum(x[0] - T, 0.0) * np.maximum(1.0 - d["H"] / x[1], 0.0)
        q = x[2] + x[3] * d["S"]
        n = 4
    if model in ("CDDTP", "SIAMTP"):
        q = q * np.exp(x[n] * d["D"])
    rate[:CHILL_START_DOY, :] = 0.0
    rate[~np.isfinite(rate)] = 0.0
    bad = ~np.isfinite(q) | (q <= 0)
    hit = np.cumsum(rate, 0) >= q[None, :]
    reached = hit.any(0) & ~bad
    out = np.full(T.shape[1], np.nan)
    out[reached] = np.argmax(hit[:, reached], 0) + 1.0
    return out


def cost(x, model, d):
    pr = predict(model, x, d)
    ok = np.isfinite(pr)
    return 1e10 if ok.sum() < 3 else float(np.sqrt(np.mean((pr[ok] - d["O"][ok]) ** 2)))


def fit(model, d):
    return dual_annealing(cost, bounds=BOUNDS[model], args=(model, d), maxiter=MAXITER, seed=SEED)


def historical_inputs(p, train):
    """Standardized SOS and P - T index for every year of cell p, using the training years for all z-scores."""
    return zscore(SOS[p], train), pt_index(P_PRE[p].astype(float), T_PRE[p].astype(float), train)
