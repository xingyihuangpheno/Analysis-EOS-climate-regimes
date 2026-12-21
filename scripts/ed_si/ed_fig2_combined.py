#!/usr/bin/env python3
"""Extended Data Fig. 2: GIMMS EOS across MAT for deciduous broadleaf and mixed forests."""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress

import _ed_common as C

# text background
BOX = dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none", alpha=0.7)
PANELS = [("a", 13, 1.0), ("b", 14, 1.1)]  # letter, veg_class, precip threshold (m)


def _trim_mean_std(s, lo=2.0, hi=98.0):
    vals = s.dropna().to_numpy(dtype=float)
    if vals.size == 0:
        return np.nan, np.nan
    q_lo, q_hi = np.nanpercentile(vals, [lo, hi])
    trimmed = vals[(vals >= q_lo) & (vals <= q_hi)]
    if trimmed.size == 0:
        return np.nan, np.nan
    return float(np.mean(trimmed)), float(np.std(trimmed, ddof=1)) if trimmed.size > 1 else 0.0


def draw_eos_by_temp(ax, df, temp_col, precip_col, eos_col, precip_threshold):
    """Mean EOS across MAT for dry and wet pixels, with breakpoint and regressions, on ax."""
    df = df.copy()
    df["precip_bin"] = np.where(df[precip_col] <= precip_threshold, 0, 1)
    out = {}
    for bin_val in sorted(df["precip_bin"].dropna().unique()):
        sub = df[df["precip_bin"] == bin_val].copy()
        if len(sub) < 5:
            continue
        sub["temp_1C_bin"] = np.floor(sub[temp_col] * 10) / 10
        counts = sub["temp_1C_bin"].value_counts()
        filt = sub[sub["temp_1C_bin"].isin(counts[counts >= 10].index)]
        if len(filt) < 5:
            continue
        raw_x, raw_y = filt[temp_col].values, filt[eos_col].values
        stats = (filt.groupby("temp_1C_bin")[eos_col]
                 .apply(lambda s: pd.Series(_trim_mean_std(s), index=["mean", "std"])).unstack())
        x = stats.index.to_numpy(dtype=float)
        y = stats["mean"].to_numpy(dtype=float)
        yerr = stats["std"].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        x, y, yerr = x[ok], y[ok], yerr[ok]
        if len(x) < 5:
            continue

        if bin_val == 0:
            ax.plot(x, y, color=C.RED, lw=2)
            ax.fill_between(x, y - yerr, y + yerr, color=C.RED, alpha=0.2)
            peak = (x >= 6.0) & (x <= 8.0)
            if not np.any(peak):
                continue
            bp = x[peak][np.argmax(y[peak])]
            out["breakpoint"] = bp
            ax.set_ylim(240, 320)
            ax.axvline(x=bp, color="black", linestyle="--")
            ax.text(bp - 0.5, 300, f"{bp:.2f}°C", color="black", fontsize=C.FS_LABEL, ha="center", bbox=BOX, zorder=6)
            left, right = raw_x <= bp, raw_x > bp
            if left.sum() >= 2 and right.sum() >= 2:
                s1, i1, r1, p1, _ = linregress(raw_x[left], raw_y[left])
                s2, i2, r2, p2, _ = linregress(raw_x[right], raw_y[right])
                xl = np.linspace(raw_x[left].min(), raw_x[left].max(), 50)
                ax.plot(xl, s1 * xl + i1, color="black", linestyle="--")
                xr = np.linspace(raw_x[right].min(), raw_x[right].max(), 50)
                ax.plot(xr, s2 * xr + i2, color="black", linestyle="--")
                ax.text(0.02, 0.02, f"Slope={s1:.2f}\nR={r1:.2f}\n{C.format_p(p1)}", transform=ax.transAxes,
                        fontsize=C.FS_ANNOT + 0.5, ha="left", va="bottom", bbox=BOX, zorder=6)
                ax.text(0.98, 0.02, f"Slope={s2:.2f}\nR={r2:.2f}\n{C.format_p(p2)}", transform=ax.transAxes,
                        fontsize=C.FS_ANNOT + 0.5, ha="right", va="bottom", bbox=BOX, zorder=6)
                out["left"], out["right"] = (s1, r1, p1), (s2, r2, p2)
            else:
                s, i, r, p, _ = linregress(raw_x, raw_y)
                xa = np.linspace(raw_x.min(), raw_x.max(), 100)
                ax.plot(xa, s * xa + i, color="black", linestyle="--")
                ax.text(0.02, 0.02, f"Slope={s:.2f}\nR={r:.2f}\n{C.format_p(p)}", transform=ax.transAxes,
                        fontsize=C.FS_ANNOT + 0.5, ha="left", va="bottom", bbox=BOX, zorder=6)
                out["all"] = (s, r, p)
        else:
            ax.plot(x, y, color="gray", lw=2)
            ax.fill_between(x, y - yerr, y + yerr, color="gray", alpha=0.2)

    ax.set_ylim(240, 340)
    ax.set_xlabel("MAT (°C)", fontsize=C.FS_LABEL)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([240, 260, 280, 300, 320, 340])
    ax.tick_params(labelsize=C.FS_TICK)
    C._region_legend(ax, "upper left")
    return out


def main():
    t0 = time.time()
    df = C.climate_filter(C.read_gimms((11, 12, 13, 14), require="eos"))
    print(f"GIMMS forest pixels after filters: {len(df)}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, (letter, veg, thr) in zip(axes, PANELS):
        sub = df[df["veg_class"] == veg]
        stats = draw_eos_by_temp(ax, sub, "annual_t", "annual_p", "eos", thr)
        print(f"veg {veg} (n={len(sub)}): {stats}")
        C.frame(ax)
        C.panel_title(ax, letter, x=-0.1 if letter == "a" else -0.04, y=1.04)
    axes[0].set_ylabel("EOS (DOY)", fontsize=C.FS_LABEL)
    axes[1].tick_params(labelleft=False)

    fig.tight_layout(w_pad=1.5)
    C.save(fig, "ED_Fig2")
    print(f"Runtime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
