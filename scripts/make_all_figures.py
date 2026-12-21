#!/usr/bin/env python3
"""Regenerate all main, Extended Data and Supplementary figures."""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "scripts"

# key: (script, output)
FIGURES = {
    # Main text
    "fig1": ("main/figure1_combined.py", "figures/main/Fig1.png"),
    "fig2": ("main/figure2_combined.py", "figures/main/Fig2.png"),
    "fig3": ("main/figure3_combined.py", "figures/main/Fig3.png"),
    "fig4": ("main/figure4_combined.py", "figures/main/Fig4.png"),
    # Extended Data
    "ed1": ("ed_si/ed_fig1_combined.py", "figures/extended_data/ED_Fig1.png"),
    "ed2": ("ed_si/ed_fig2_combined.py", "figures/extended_data/ED_Fig2.png"),
    "ed3": ("ed_si/ed_fig3_combined.py", "figures/extended_data/ED_Fig3.png"),
    # Supplementary Information
    "s1": ("ed_si/fig_s1_combined.py", "figures/supplementary/Fig_S1.png"),
    "s2": ("ed_si/fig_s2_combined.py", "figures/supplementary/Fig_S2.png"),
    "s3": ("ed_si/fig_s3_combined.py", "figures/supplementary/Fig_S3.png"),
    "s4": ("ed_si/fig_s4_combined.py", "figures/supplementary/Fig_S4.png"),
    "s5": ("ed_si/fig_s5_combined.py", "figures/supplementary/Fig_S5.png"),
    "s6": ("ed_si/fig_s6_combined.py", "figures/supplementary/Fig_S6.png"),
    "s7": ("ed_si/fig_s7_combined.py", "figures/supplementary/Fig_S7.png"),
    "s8": ("ed_si/fig_s8_combined.py", "figures/supplementary/Fig_S8.png"),
    "s9": ("ed_si/fig_s9_combined.py", "figures/supplementary/Fig_S9.png"),
}


def main(argv):
    keys = [k.lower() for k in argv] or list(FIGURES)
    unknown = [k for k in keys if k not in FIGURES]
    if unknown:
        sys.exit(f"Unknown figure(s): {unknown}. Choose from: {', '.join(FIGURES)}")

    results = []
    for key in keys:
        script, out = FIGURES[key]
        print(f"\n=== {key}: {script} ===", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(S / script)], cwd=ROOT)
        dt = time.time() - t0
        ok = proc.returncode == 0 and (ROOT / out).exists()
        results.append((key, ok, dt, out))

    print("\n=== Summary ===")
    for key, ok, dt, out in results:
        print(f"{'OK  ' if ok else 'FAIL'} {key:5s} {dt:7.1f}s  {out}")
    if not all(ok for _, ok, _, _ in results):
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
