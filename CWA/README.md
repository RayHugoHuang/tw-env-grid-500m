# Taiwan CWA CODiS Weather Pipeline & 72h Forecast Error Profiling

End-to-end pipeline for Taiwan CWA CODiS hourly observations (2021–2025): automated download, smoothed k-NN IDW spatial gridding (`(T, 5, 800, 400)` default / 7ch optional HDF5), LOSO-CV validation, and Open-Meteo 72h NWP error profiling for downstream spatiotemporal modeling.

---

## 1. Pipeline Overview

```mermaid
%%{init: {'themeVariables': {'fontSize': '18px'}, 'flowchart': {'nodeSpacing': 16, 'rankSpacing': 28, 'padding': 10, 'wrappingWidth': 600}}}%%
flowchart TD
    A["CODiS API + sta_list"] --> B["download_codis_hourly.py"] --> D["output/parquet/"]
    D --> E["build_grid_h5.py"] --> F["cwa_grid_2021_2025.h5"] --> G["visualize_grid_h5.py"]
    D --> H["cv_idw_params.py"] --> I["idw_loso_cv.csv"]
    D --> J["plot_stations_by_year.py"] --> K["stations_by_year.png"]
    D --> L["profile_forecast_error.py"] --> O["forecast_error_72h.csv/.png"]
    M["Open-Meteo (day0-day3)"] --> L
```

---

## 2. Quick Start & Scripts

All scripts are configured via a top-level editable `@dataclass` `CONFIG` (no CLI arguments).

```bash
pip install -r requirements.txt
```

| Script | Role | Key Output |
| :--- | :--- | :--- |
| `download_codis_hourly.py` | Threaded CODiS downloader, sentinel cleaner (`-9.8 -> 0.0`, invalid negatives `-> NaN`), `23:59 -> 00:00` normalizer | `output/csv/`, `output/parquet/` |
| `build_grid_h5.py` | Numba smoothed k-NN IDW (`k=10, s=2.0 km`, per-year KDTree `pool_k=48`, 10m land mask) | `output/cwa_grid_2021_2025.h5` |
| `cv_idw_params.py` | 20,000-hour LOSO-CV (4,000/yr) over `k=1..20, s=0..12 km` | `output/idw_loso_cv.csv` |
| `profile_forecast_error.py` | Open-Meteo `previous-runs-api` vs CWA 1–72h error & AR(1) profiling | `output/forecast_error_72h.csv`, `.png` |
| `visualize_grid_h5.py` | Adaptive geographic snapshot (6-panel for 5ch, 8-panel for 7ch) with 10m Taiwan coastline | `output/grid_preview.png` |
| `plot_stations_by_year.py` | Yearly active station map by type (`cwb`, `agr`, `auto_*`) | `output/stations_by_year.png` |

---

## 3. Core Channels & HDF5 Grid Specification

- **Domain**: South-to-North `800 × 400` (`21.5°N–25.5°N`, `120.0°E–122.0°E`, `0.005°` ≈ 500 m), ocean = `NaN`.
- **HDF5 (`output/cwa_grid_2021_2025.h5`)**: `data` `(T, 5, 800, 400)` default (set `CONFIG.channels = ALL_CHANNELS` for 7ch), `float16` (`lzf` + byte-shuffle, chunk `(1, C, 800, 400)`, optional `gzip`), `timestamps` (UTC+8 ISO-8601), `channels`, `lat`, `lon`, `land_mask`, `written`.

| Raw CODiS Column | Grid Channel | Default H5 | Description | Unit |
| :--- | :--- | :---: | :--- | :--- |
| `Tx` | `Tx` | Yes | Instantaneous air temperature | °C |
| `RH` | `RH` | Yes | Relative humidity | % |
| `StnPres` | `StnPres` | Yes | Station pressure | hPa |
| `WS`, `WD` | `U`, `V` | Yes | Wind vectors (`-WS·sin(WD)`, `-WS·cos(WD)`) | m/s |
| `Precp` | `Precp` | Optional (7ch) | Hourly precipitation (`-9.8 -> 0.0`) | mm/h |
| `GloblRad` | `GloblRad` | Optional (7ch) | Global solar radiation | MJ/m² |

### Active Stations & Gridded Output Preview

<img src="assets/stations_by_year.png" width="780" alt="Yearly Active Stations" />

<img src="assets/grid_preview.png" width="680" alt="8-Panel Grid Preview" />

---

## 4. IDW Hyperparameter Validation (LOSO-CV)

20,000-hour Leave-One-Station-Out CV (4,000 random hours/year, 2021–2025) across 260 `(k, s)` pairs (`k = 1..20`, `s = 0..12 km`) confirms **`k = 10, s = 2.0 km`** (`mean_rel_RMSE = 1.00903`) as a stable interior optimum.

<img src="assets/loso_cv_comic.png" width="680" alt="LOSO-CV Workflow & Error Surface" />

---

## 5. 72h NWP Forecast Error Profiling (Open-Meteo vs CWA)

To synthesize realistic 72h forecast inputs during training without downloading multi-year gridded NWP archives, `profile_forecast_error.py` benchmarks [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) (`best_match`, combining DWD ICON, ECMWF IFS, JMA MSM, and NOAA GFS) against 80 spatially dispersed CWA stations in **2024** (`<= 2024` training split, zero 2025 leakage).

<img src="assets/forecast_profiling_comic.png" width="680" alt="72h Forecast Error Profiling" />

- **Metrics (`output/forecast_error_72h.csv`)**: `bias`, `mae`, `rmse`, `std`, `abs_p10`, `abs_p50`, `abs_p90`, `err_p10`, `err_p90`, and trajectory lag-1 autocorrelation `ar1_rho` across `lead_h = 1..72` (daytime mask `> 0.01 MJ/m²` on `GloblRad`).
- **Diurnal Peaks**: Fixed 00:00 UTC (08:00 LT) initialization locks `lead_h` to local time (`LT = (lead_h + 8) % 24`), creating 24h peaks at **13:00–16:00 LT** riding on slow 1–72h growth. Downstream noise injection should smooth over 24h or factorize by `(LT_hour, lead_day)`.

<img src="assets/forecast_error_72h.png" width="780" alt="72h Forecast Error Curves" />

---

## 6. References & Data Sources

- **CWA CODiS**: Central Weather Administration Climate Observation Data Inquire Service — [codis.cwa.gov.tw](https://codis.cwa.gov.tw/)
- **CODiS API Reference Repo**: [Raingel/historical_weather](https://github.com/Raingel/historical_weather) (referenced for CODiS `report_date` endpoint, station types, and column aliases)
- **Open-Meteo**: [Previous Runs API Docs](https://open-meteo.com/en/docs/previous-runs-api); Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Zenodo. [doi:10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)
- **Land Mask & Coastline**: [Natural Earth 10m Physical Vectors](https://www.naturalearthdata.com/) (via Cartopy)
- **IDW Interpolation**: Shepard, D. (1968). *A two-dimensional interpolation function for irregularly-spaced data*. Proc. 23rd ACM National Conference, 517–524.
