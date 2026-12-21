#!/usr/bin/env python3
"""Extended Data Fig. 1: MODIS and VIIRS EOS across MAT and MAP."""
import time

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

import _ed_common as C

MIN_Z_COUNT = 50  # denser MODIS/VIIRS grids
VLIMS = {"modis": (235, 285), "viirs": (245, 295)}
PANELS = [("a", "modis", "MODIS"), ("b", "viirs", "VIIRS")]


def main():
    t0 = time.time()
    fig = plt.figure(figsize=(12.5, 5.6))
    # Two panel columns; inside each: main axes column + colorbar column.
    left0, colw, cbar_gap, cbar_w, col_gap = 0.06, 0.34, 0.03, 0.013, 0.13
    top, h_heat, h_gap, h_line = 0.90, 0.38, 0.07, 0.33

    for k, (letter, sat, name) in enumerate(PANELS):
        print(f"=== {name} ===", flush=True)
        df = C.climate_filter(C.read_modis_viirs(sat))
        print(f"  pixels after filters: {len(df)}")
        x, y, z = C.filter_extremes(df, "annual_t", "annual_p", "eos")

        left = left0 + k * (colw + cbar_gap + cbar_w + col_gap)
        ax_h = fig.add_axes([left, top - h_heat, colw, h_heat])
        ax_l = fig.add_axes([left, top - h_heat - h_gap - h_line, colw, h_line])
        y_mid = top - (h_heat + h_gap + h_line) / 2
        cax = fig.add_axes([left + colw + cbar_gap, y_mid - 0.29, cbar_w, 0.58])

        norm = C.draw_eos_heatmap(ax_h, x, y, z, VLIMS[sat], MIN_Z_COUNT, sat)
        C.draw_eos_line(ax_l, x, y, z, sat)
        ax_l.yaxis.set_major_locator(MultipleLocator(20))
        vmin, vmax = VLIMS[sat]
        C.add_colorbar(fig, cax, norm, "EOS (DOY)", np.arange(vmin + 10, vmax, 10).tolist())

        for ax in (ax_h, ax_l):
            C.frame(ax)
        C.panel_title(ax_h, letter, name, x=-0.2, y=1.05)
        # Align y-labels of the stacked axes
        ax_h.yaxis.set_label_coords(-0.12, 0.5)
        ax_l.yaxis.set_label_coords(-0.12, 0.5)

    C.save(fig, "ED_Fig1")
    print(f"Runtime: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
