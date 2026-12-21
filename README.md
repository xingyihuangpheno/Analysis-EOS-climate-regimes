# Climate Regimes Shape Divergent Responses of Autumn Phenology across the Northern Hemisphere

Data and code for the main, Extended Data and Supplementary figures.

## Data access
https://zenodo.org/records/23105727

## Project layout

```
data/
  raw/                    Input data
    satellite_data/         GIMMS, MODIS and VIIRS phenology; base raster
    climate_data/           Annual climate tables and daily T, P and radiation images 1982-2024 (about 36 GB)
    pep725_data/            PEP725 ground observations
    phenocam_data/          PhenoCam sites
    flux_data/              FLUXNET sites
    spruce_data/            SPRUCE warming experiment
    veg_class_data/         Vegetation classes
    shapefiles/             Natural Earth coastlines and land (10m and 110m)
    cesm2/                  CESM2 daily T and P 2025-2100 at the model cells (cells/), and a 20-cell sample
  processed/              Intermediate results produced by scripts/analysis and read by the figure scripts
    preseason_cache/        Preseason T, P, radiation and SOS per pixel (Fig. 2)
    dml/                    Double machine learning coefficients (Fig. 3)
    model_inputs/           Phenology-model inputs per 1.25 x 0.94 degree cell (EOS, SOS, daily T and P)
    model_evaluation/       Cross-validated predictions and metrics (Fig. 4a, Fig. S5-S6)
    projections/            EOS projections 2025-2100 under SSP2-4.5 and SSP5-8.5 (Fig. 4b-c, Fig. S7-S8)
scripts/
  analysis/               Computations that produce data/processed
  main/                   Fig. 1-4
  ed_si/                  Extended Data Fig. 1-3 and Fig. S1-S9
  make_all_figures.py     Draws every figure
figures/
  main/                   Fig1.png ... Fig4.png
  extended_data/          ED_Fig1.png ... ED_Fig3.png
  supplementary/          Fig_S1.png ... Fig_S9.png
```

## Installation

Tested on macOS 15 with Python 3.13.9. 16 GB of RAM is recommended; no GPU is needed. Versions used: numpy 2.3.5,
pandas 2.3.3, matplotlib 3.10.7, scipy 1.16.3, scikit-learn 1.6.1, statsmodels 0.14.5, seaborn 0.13.2, joblib 1.5.2,
rasterio 1.4.3, geopandas 1.1.1, shapely 2.1.2, cartopy 0.25.0, econml 0.16.0, pyarrow 23.0.0, xarray 2025.12.0,
netCDF4 1.7.3.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `rasterio` or `cartopy` fails to install, use conda:

```bash
conda create -n phenology python=3.11 -y
conda activate phenology
conda install -c conda-forge numpy pandas matplotlib scipy scikit-learn statsmodels seaborn joblib rasterio geopandas shapely cartopy pyarrow xarray netcdf4 -y
python -m pip install econml
```

## Making the figures

```bash
python scripts/make_all_figures.py
```

This draws all 16 figures from `data/raw` and `data/processed`. To draw only some of them:

```bash
python scripts/make_all_figures.py fig1 fig4 s5
```

Keys: `fig1`-`fig4`, `ed1`-`ed3`, `s1`-`s9`. Each script can also be run on its own.

| Figure | Script | Output |
|---|---|---|
| Fig. 1 | `scripts/main/figure1_combined.py` | `figures/main/Fig1.png` |
| Fig. 2 | `scripts/main/figure2_combined.py` | `figures/main/Fig2.png` |
| Fig. 3 | `scripts/main/figure3_combined.py` | `figures/main/Fig3.png` |
| Fig. 4 | `scripts/main/figure4_combined.py` | `figures/main/Fig4.png` |
| Extended Data Fig. 1 | `scripts/ed_si/ed_fig1_combined.py` | `figures/extended_data/ED_Fig1.png` |
| Extended Data Fig. 2 | `scripts/ed_si/ed_fig2_combined.py` | `figures/extended_data/ED_Fig2.png` |
| Extended Data Fig. 3 | `scripts/ed_si/ed_fig3_combined.py` | `figures/extended_data/ED_Fig3.png` |
| Fig. S1 | `scripts/ed_si/fig_s1_combined.py` | `figures/supplementary/Fig_S1.png` |
| Fig. S2 | `scripts/ed_si/fig_s2_combined.py` | `figures/supplementary/Fig_S2.png` |
| Fig. S3 | `scripts/ed_si/fig_s3_combined.py` | `figures/supplementary/Fig_S3.png` |
| Fig. S4 | `scripts/ed_si/fig_s4_combined.py` | `figures/supplementary/Fig_S4.png` |
| Fig. S5 (RMSE maps) | `scripts/ed_si/fig_s5_combined.py` | `figures/supplementary/Fig_S5.png` |
| Fig. S6 (KGE maps) | `scripts/ed_si/fig_s6_combined.py` | `figures/supplementary/Fig_S6.png` |
| Fig. S7 (EOS change, SSP2-4.5) | `scripts/ed_si/fig_s7_combined.py` | `figures/supplementary/Fig_S7.png` |
| Fig. S8 (EOS change, SSP5-8.5) | `scripts/ed_si/fig_s8_combined.py` | `figures/supplementary/Fig_S8.png` |
| Fig. S9 | `scripts/ed_si/fig_s9_combined.py` | `figures/supplementary/Fig_S9.png` |

## Phenology models

`scripts/analysis/pt_models.py` defines four threshold models of the end of season (EOS). Cold degree-days
accumulate from DOY 174, and EOS is the first day the sum reaches a critical threshold:

- **CDD**: rate max(Tb - T, 0); threshold F.
- **SIAM**: rate max(Tb - T, 0) x max(1 - L/Pb, 0), L = day length; threshold F + b Sa, Sa = z(SOS).
- **CDDTP**, **SIAMTP**: the CDD and SIAM thresholds multiplied by exp(a D), where
  D = z(z(P_pre) - z(T_pre)) is a preseason precipitation-minus-temperature index
  (low D = hot and dry preseason). P_pre and T_pre use each pixel's preseason windows from Fig. 2.

## Recomputing data/processed

The figure scripts read the files in `data/processed`. To rebuild them from `data/raw`, run in order:

1. **Preseason climate per pixel, Fig. 2-3** (about 20 min): T, P and radiation over the 1-9 months
   before each pixel's mean EOS, and the window with the largest |r| with EOS.

   ```bash
   python scripts/analysis/build_preseason.py        # -> data/processed/preseason_cache/
   ```

2. **Model inputs per cell, Fig. 4 and Fig. S5-S8** (about 15 min): GIMMS pixels with 41 complete years
   averaged onto the CESM2 grid, daily T and P per cell, preseason T and P over the step-1 windows, and the list of
   2,093 evaluated cells.

   ```bash
   python scripts/analysis/build_model_inputs.py     # -> data/processed/model_inputs/, model_evaluation/cells.csv
   ```

   Both scripts take `--out DIR` to write to another folder.

3. **Fig. 3 DML coefficients** (about 3 min): `python scripts/analysis/compute_dml.py`

4. **Model evaluation, Fig. 4a and Fig. S5-S6** (about 7 min on 12 cores): random 8-fold cross-validation over
   years for all 2,093 cells.

   ```bash
   python scripts/analysis/run_cv_evaluation.py
   ```

5. **Future projections, Fig. 4b-c and Fig. S7-S8** (about 5 min): uses the CESM2 cells in `data/raw/cesm2/cells`.

   ```bash
   python scripts/analysis/project_eos.py
   ```

   `data/raw/cesm2/cells` was extracted from the CESM2 daily data (about 14 GB, not included) with
   `download_cesm2.py` (requires `intake-esgf`) and `extract_cesm2_cells.py`, with `FUT_DATA` set to the download
   folder. `python scripts/analysis/project_eos.py --demo` runs the 20-cell sample.

## License

Apache License, Version 2.0. See `LICENSE`.
