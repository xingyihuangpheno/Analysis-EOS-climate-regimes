#!/usr/bin/env python3
"""Extended Data Fig. 3: SOS across MAT and MAP for GIMMS, MODIS and VIIRS."""
import time

import matplotlib.pyplot as plt

import _ed_common as C

PANELS = [("a", "gimms", "GIMMS"), ("b", "modis", "MODIS"), ("c", "viirs", "VIIRS")]
VLIMS = {"gimms": (90, 162), "modis": (90, 162), "viirs": (110, 170)}


def cbar_ticks(vlim):  # colour bar
    if vlim == (90, 162):
        return [100, 120, 140, 160]
    if vlim == (110, 170):
        return [120, 140, 160]
    return [120, 140, 160, 180]


def load(sat):
    if sat == "gimms":
        df = C.read_gimms((12, 13, 14), require="sos")
    else:
        df = C.read_modis_viirs(sat)
    return C.climate_filter(df)


def main():
    t0 = time.time()
    fig = plt.figure(figsize=(15.5, 4.4))
    left0, colw, cbar_gap, cbar_w, col_gap = 0.05, 0.205, 0.015, 0.009, 0.11
    top, h_heat, h_gap, h_line = 0.90, 0.46, 0.06, 0.34

    for k, (letter, sat, name) in enumerate(PANELS):
        print(f"=== {name} ===", flush=True)
        df = load(sat)
        print(f"  pixels after filters: {len(df)}")
        x, y, z = C.filter_extremes(df, "annual_t", "annual_p", "sos")
        vlim = VLIMS[sat]
        min_z_count = 10 if sat == "gimms" else 50

        left = left0 + k * (colw + cbar_gap + cbar_w + col_gap)
        ax_h = fig.add_axes([left, top - h_heat, colw, h_heat])
        ax_l = fig.add_axes([left, top - h_heat - h_gap - h_line, colw, h_line])
        cax = fig.add_axes([left + colw + cbar_gap, top - h_heat, cbar_w, h_heat])

        norm = C.draw_sos_heatmap(ax_h, x, y, z, vlim, min_z_count, sat)
        C.draw_sos_line(ax_l, x, y, z, sat)
        C.add_colorbar(fig, cax, norm, "SOS (DOY)", cbar_ticks(vlim))

        for ax in (ax_h, ax_l):
            C.frame(ax)
            ax.yaxis.set_label_coords(-0.17, 0.5)
        C.panel_title(ax_h, letter, name, x=-0.24, y=1.04)

    C.save(fig, "ED_Fig3")
    print(f"Runtime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
