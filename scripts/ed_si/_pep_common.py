"""PEP725 panels (Fig. 1b, Fig. S3): EOS across MAT bins for dry and wet sites."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from scipy.stats import linregress

DRY_LABEL, WET_LABEL = "Dry regions", "Wet regions"
BIN_WIDTH = 0.5


def bin_means(g):
    s = g.groupby("Temp_Bin", observed=True)["mean_EOS"].agg(["mean", "sem", "count"])
    s["sd"] = g.groupby("Temp_Bin", observed=True)["mean_EOS"].std(ddof=0)  # as np.nanstd in Fig. 1a
    s["x"] = s.index.astype(float) + BIN_WIDTH / 2
    return s


def _p(p):
    return "p<0.01" if p < 0.01 else "p<0.05" if p < 0.05 else f"p={p:.2f}"


def _fit(ax, s, sites, color, pos, fs):
    f = linregress(s["x"], s["mean"])
    g = sites[sites["Temp_Bin"].astype(float).isin(s.index.astype(float))]
    p = linregress(g["mean_Temp"], g["mean_EOS"]).pvalue
    x = np.array([s["x"].min(), s["x"].max()])
    ax.plot(x, f.intercept + f.slope * x, "--", color=color, lw=1.8, zorder=3)
    ax.text(pos[0], pos[1], f"R²={f.rvalue ** 2:.2f}, {_p(p)}", transform=ax.transAxes,
            ha=pos[2] if len(pos) > 2 else "left", color=color, fontsize=fs)


def draw_pep_trend(ax, data, dry_c, wet_c="gray", x_start=8.0, fs_label=12, fs_tick=10, fs_annot=10,
                   ylabel=True, legend=True, err="2se", ms=6, ylim=None, ystep=10, mew=0.6, offset=0.05):
    """Bin means of EOS across MAT for dry and wet sites, with linear fits."""
    data = data[data["Temp_Bin"].astype(float) >= x_start]
    dry = data[data["Precip_Group"] == DRY_LABEL]
    wet = data[data["Precip_Group"] == WET_LABEL]
    sd, sw = bin_means(dry), bin_means(wet)
    for s in (sd, sw):
        s["err"] = s["sd"] if err == "sd" else 2 * s["sem"]
    for s, c, off in ((sd, dry_c, -offset), (sw, wet_c, offset)):
        ax.errorbar(s["x"] + off, s["mean"], yerr=s["err"], fmt="o", ms=ms, color=c, mec="white", mew=mew,
                    elinewidth=1.2, capsize=0, zorder=4)
    x_hi = max(sd["x"].max(), sw["x"].max()) + BIN_WIDTH / 2

    tp = float(sd["mean"].idxmax()) + BIN_WIDTH / 2
    if tp < sd["x"].max():
        _fit(ax, sd[sd["x"] <= tp], dry, dry_c, (0.40, 0.05, "center"), fs_annot)
        _fit(ax, sd[sd["x"] >= tp], dry, dry_c, (0.98, 0.05, "right"), fs_annot)
        ax.axvline(tp, color=dry_c, lw=1.0, alpha=0.4, zorder=1)
    else:
        _fit(ax, sd, dry, dry_c, (0.50, 0.05), fs_annot)
    _fit(ax, sw, wet, wet_c, (0.03, 0.66), fs_annot)

    lo = min((sd["mean"] - sd["err"]).min(), (sw["mean"] - sw["err"]).min())
    hi = max((sd["mean"] + sd["err"]).max(), (sw["mean"] + sw["err"]).max())
    pad = 0.12 * (hi - lo)
    ax.set_ylim(*(ylim or (lo - 1.8 * pad, hi + 2.6 * pad)))
    ax.yaxis.set_major_locator(MultipleLocator(ystep))
    ax.set_xlim(x_start, max(x_hi, np.ceil(x_hi)))
    ax.set_xticks(np.arange(np.ceil(x_start), ax.get_xlim()[1] + 1e-9, 1))
    ax.set_xlabel("MAT (°C)", fontsize=fs_label)
    ax.set_ylabel("EOS (DOY)" if ylabel else "", fontsize=fs_label)
    ax.tick_params(labelsize=fs_tick, top=False, right=False)
    ax.grid(False)
    if legend:
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color=dry_c, ms=ms, label="Dry sites"),
                           Line2D([], [], marker="o", ls="", color=wet_c, ms=ms, label="Wet sites")],
                  loc="upper left", frameon=False, fontsize=fs_annot)
    return tp
