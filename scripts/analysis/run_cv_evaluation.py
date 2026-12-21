#!/usr/bin/env python3
"""Cross-validated evaluation of CDD, CDDTP, SIAM and SIAMTP on all 2,093 cells (Fig. 4a, Fig. S5-S6)."""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pt_models as M  # noqa: E402

PRED_CSV = M.CACHE_DIR / "cv_predictions_random8.csv"
METRIC_CSV = M.CACHE_DIR / "cv_metrics_random8.csv"
NFOLDS = 8
FOLDS = list(KFold(NFOLDS, shuffle=True, random_state=M.SEED).split(np.arange(len(M.YEARS))))


def cv_cell(p, k):
    v = M.valid_years(p)
    tr, te = np.intersect1d(v, FOLDS[k][0]), np.intersect1d(v, FOLDS[k][1])
    S, D = M.historical_inputs(p, tr)
    dtr = M.pack(M.DAILY_T[p][:, tr], M.LATS[p], S[tr], D[tr], M.EOS[p, tr])
    dte = M.pack(M.DAILY_T[p][:, te], M.LATS[p], S[te], D[te], M.EOS[p, te])
    rows = []
    for m in M.MODELS:
        pr = M.predict(m, M.fit(m, dtr).x, dte)
        rows += [dict(pixel=p, fold=k, year=int(M.YEARS[y]), model=m, obs=M.EOS[p, y], pred=v_)
                 for y, v_ in zip(te, pr)]
    return rows


def metrics(pred):
    w = pred.pivot_table(index=["pixel", "year"], columns="model", values="pred")[M.MODELS].dropna()
    obs = pred.groupby(["pixel", "year"]).obs.first().loc[w.index]
    rows = []
    for p, g in w.groupby(level=0):
        o = obs.loc[g.index].to_numpy()
        if len(o) < 5 or np.std(o) == 0:
            continue
        for m in M.MODELS:
            s = g[m].to_numpy()
            e = s - o
            r = np.corrcoef(o, s)[0, 1]
            rows.append(dict(
                pixel=p, latitude=M.LATS[p], longitude=M.LONS[p], region=M.region(p), model=m, n_years=len(o),
                rmse=np.sqrt(np.mean(e ** 2)), mae=np.mean(np.abs(e)), bias=e.mean(), r=r,
                nse=1 - np.sum(e ** 2) / np.sum((o - o.mean()) ** 2),
                kge=1 - np.sqrt((r - 1) ** 2 + (np.std(s) / np.std(o) - 1) ** 2 + (np.mean(s) / np.mean(o) - 1) ** 2)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncells", type=int, default=0, help="only the first N cells (test run)")
    ap.add_argument("--njobs", type=int, default=int(os.environ.get("NJOBS", -1)))
    ap.add_argument("--metrics-only", action="store_true")
    a = ap.parse_args()
    pred_csv, metric_csv = PRED_CSV, METRIC_CSV
    if a.ncells:
        pred_csv, metric_csv = (f.with_name(f.stem + "_test.csv") for f in (PRED_CSV, METRIC_CSV))
    if not a.metrics_only:
        t0 = time.time()
        cl = M.cells()[: a.ncells or None]
        out = Parallel(n_jobs=a.njobs, verbose=5)(delayed(cv_cell)(p, k) for p in cl for k in range(NFOLDS))
        pd.DataFrame([r for x in out for r in x]).to_csv(pred_csv, index=False)
        print(f"saved {pred_csv} ({len(cl)} cells, {time.time() - t0:.0f} s)")
    m = metrics(pd.read_csv(pred_csv))
    m.to_csv(metric_csv, index=False)
    print(f"saved {metric_csv}")
    print(m.groupby(["region", "model"])[["rmse", "kge"]].mean().round(3).unstack())


if __name__ == "__main__":
    main()
