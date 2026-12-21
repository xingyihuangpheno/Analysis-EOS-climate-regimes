"""Accuracy maps: Fig. S5 (RMSE) and Fig. S6 (KGE) of CDD, CDDTP, SIAM and SIAMTP."""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, TwoSlopeNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _map_common as mc  # noqa: E402

CACHE_DIR = mc.ROOT / "data/processed/model_evaluation"
FP_EVAL = CACHE_DIR / "cv_metrics_random8.csv"   # scripts/analysis/run_cv_evaluation.py

CFG = {
    "rmse": dict(vmin=4, vmax=17, ticks=[5, 10, 15], label="RMSE (days)",
                 dlim=1.5, dticks=[-1.5, -0.75, 0, 0.75, 1.5],
                 dlabel="ΔRMSE (days)", dname="ΔRMSE",
                 out="Fig_S5.png"),
    "kge": dict(vmin=0, vmax=0.65, ticks=[0, 0.2, 0.4, 0.6], label="KGE",
                dlim=0.25, dticks=[-0.25, -0.125, 0, 0.125, 0.25],
                dlabel="ΔKGE", dname="ΔKGE",
                out="Fig_S6.png"),
}
PAIRS = (("CDD", "CDDTP"), ("SIAM", "SIAMTP"))


def load_eval():
    df = pd.read_csv(FP_EVAL)
    print("Loaded", FP_EVAL, "| rows:", len(df), "| cells:", df["pixel"].nunique())
    return df


def diff_table(df_long, metric):
    wide = df_long.pivot_table(index=["pixel", "latitude", "longitude"], columns="model",
                               values=metric, aggfunc="first").reset_index()
    for base, pm in PAIRS:
        col = f"{base}_to_{pm}"
        wide[col] = (wide[base] - wide[pm]) if metric == "rmse" else (wide[pm] - wide[base])
    return wide


def draw_metric_map(ax, df_long, model, metric, setup, norm):
    sub = df_long[df_long["model"] == model][["latitude", "longitude", metric]].copy()
    rast = mc.rasterize_values(sub, metric, setup)
    mc.polar_map(ax, skip_lons=())
    return mc.imshow_raster(ax, rast, setup, cmap=mc.FIG1_CMAP, norm=norm)


def draw_diff_map(ax, wide, col, setup, norm):
    rast = mc.rasterize_values(wide[["latitude", "longitude", col]].copy(), col, setup)
    mc.polar_map(ax, skip_lons=())
    return mc.imshow_raster(ax, rast, setup, cmap=plt.cm.RdBu_r, norm=norm)


def main(metric):
    t0 = time.time()
    cfg = CFG[metric]
    df_long = load_eval()
    setup = mc.polar_land_setup()
    wide = diff_table(df_long, metric)
    for base, pm in PAIRS:
        v = wide[f"{base}_to_{pm}"]
        print(f"{cfg['dname']} {pm} vs {base}: mean={v.mean():.3f}, "
              f">0 (P better) = {100 * (v > 0).mean():.1f}%")

    norm = Normalize(vmin=cfg["vmin"], vmax=cfg["vmax"])
    dnorm = TwoSlopeNorm(vmin=-cfg["dlim"], vcenter=0.0, vmax=cfg["dlim"])

    # Layout (inches)
    W, H = 14.4, 9.0
    fig = plt.figure(figsize=(W, H))
    m = 3.7                                    # map size (in)
    xs = [0.40, 4.75, 9.90]                    # map left edges (in)
    ys = [4.80, 0.30]                          # map bottom edges (in)
    axes = {}
    for r in range(2):
        for c in range(3):
            axes[(r, c)] = fig.add_axes([xs[c] / W, ys[r] / H, m / W, m / H],
                                        projection=mc.POLAR)

    rows = [("CDD", "CDDTP"), ("SIAM", "SIAMTP")]
    letters = iter("abcdef")
    for r, (base, pm) in enumerate(rows):
        im = draw_metric_map(axes[(r, 0)], df_long, base, metric, setup, norm)
        draw_metric_map(axes[(r, 1)], df_long, pm, metric, setup, norm)
        dim = draw_diff_map(axes[(r, 2)], wide, f"{base}_to_{pm}", setup, dnorm)
        name = pm
        diff = f"{base} − {name}" if metric == "rmse" else f"{name} − {base}"   # positive = P - T model better
        for c, title in enumerate([base, name, f"{cfg['dname']} ({diff})"]):
            mc.panel_label(axes[(r, c)], next(letters), title, x=-0.04, y=1.09)

    cb_h = 2.9
    cb_y = (H - cb_h) / 2 / H
    cax1 = fig.add_axes([8.85 / W, cb_y, 0.15 / W, cb_h / H])
    cb1 = fig.colorbar(im, cax=cax1)
    cb1.set_ticks(cfg["ticks"])
    cb1.set_label(cfg["label"], fontsize=mc.FS_CBAR)
    cb1.ax.tick_params(labelsize=mc.FS_CBAR_TICK)

    cax2 = fig.add_axes([13.85 / W, cb_y, 0.15 / W, cb_h / H])
    cb2 = fig.colorbar(dim, cax=cax2)
    cb2.set_ticks(cfg["dticks"])
    cb2.set_label(cfg["dlabel"], fontsize=mc.FS_CBAR)
    cb2.ax.tick_params(labelsize=mc.FS_CBAR_TICK)

    mc.save(fig, cfg["out"])
    print(f"Done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "rmse")
