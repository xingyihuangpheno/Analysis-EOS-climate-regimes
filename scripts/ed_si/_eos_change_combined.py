"""Projection maps: Fig. S7 (SSP2-4.5) and Fig. S8 (SSP5-8.5), EOS change of CDD, CDDTP, SIAM and SIAMTP."""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _map_common as mc  # noqa: E402

PROJ_DIR = mc.ROOT / "data/processed/projections"
MODELS = ["CDD", "CDDTP", "SIAM", "SIAMTP"]
CFG = {
    "ssp245": dict(vmin=-7, vmax=17, out="Fig_S7.png"),
    "ssp585": dict(vmin=-7, vmax=32, out="Fig_S8.png"),
}


def eos_change(ssp):
    fp = PROJ_DIR / f"eos_{ssp}_2025_2100.csv"
    d = pd.read_csv(fp, usecols=["pixel", "latitude", "longitude", "model", "not_reached", "delay"])
    print(f"Loaded {fp} | cells={d.pixel.nunique()}")
    d["predicted_eos_change"] = d["delay"].where(d["not_reached"] < 76)
    return d


def draw_change_map(ax, diff_df, model, setup, vmin, vmax, cmap):
    sub = diff_df[diff_df["model"] == model]
    rast = mc.rasterize_values(sub, "predicted_eos_change", setup)
    rast = np.clip(rast, vmin, vmax)
    mc.polar_map(ax)
    return mc.imshow_raster(ax, rast, setup, cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))


def main(ssp):
    t0 = time.time()
    cfg = CFG[ssp]
    vmin, vmax = cfg["vmin"], cfg["vmax"]
    diff_df = eos_change(ssp)
    print(diff_df.groupby("model")["predicted_eos_change"]
          .agg(["mean", "std", "min", "max"]).round(2))
    setup = mc.polar_land_setup()
    cmap = mc.FIG1_CMAP.copy()
    cmap.set_bad((0, 0, 0, 0))

    W, H = 10.0, 11.0
    fig = plt.figure(figsize=(W, H))
    m = 4.3
    xs = [0.35, 5.35]
    ys = [5.95, 0.95]
    im = None
    for i, model in enumerate(MODELS):
        r, c = divmod(i, 2)
        ax = fig.add_axes([xs[c] / W, ys[r] / H, m / W, m / H], projection=mc.POLAR)
        im = draw_change_map(ax, diff_df, model, setup, vmin, vmax, cmap)
        mc.panel_label(ax, "abcd"[i], model, x=-0.04, y=1.07)

    cax = fig.add_axes([2.5 / W, 0.30 / H, 5.0 / W, 0.22 / H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("EOS Change (days)", fontsize=mc.FS_CBAR + 1)
    tick0 = int(np.ceil(vmin / 5.0) * 5)
    tick1 = int(np.floor(vmax / 5.0) * 5)
    cb.set_ticks(np.arange(tick0, tick1 + 1, 5))
    cb.ax.tick_params(labelsize=mc.FS_CBAR_TICK + 0.5)

    mc.save(fig, cfg["out"])
    print(f"Done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ssp245")
