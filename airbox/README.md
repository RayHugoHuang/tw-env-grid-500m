# Airbox Data Preprocessing & Visualization

Data pipeline for aggregating Taiwan MOENV / Civil IoT micro-sensor (Airbox) PM2.5 observations onto the shared `0.005°` (`800 × 400`) WGS84 grid with dynamic P95 intra-cell QC and Cartopy spatiotemporal video validation.

## Pipeline Overview

```mermaid
%%{init: {'themeVariables': {'fontSize': '18px'}, 'flowchart': {'nodeSpacing': 16, 'rankSpacing': 28, 'padding': 10, 'wrappingWidth': 600}}}%%
flowchart TD
    Z["raw/2021–2025/*.zip"] --> P["process_pm25.py"]
    S["MOENV_iot_station.csv"] --> P
    P --> C["output/iot_data/YYYY/pm25_hourly_YYYYMM.csv"]
    C --> G["get_iot.py"] --> H["output/pm25_grid_2021_2025.h5 (T, 3, 800, 400)"]
    C --> V["visualize_pm25.py -> output/videos/*.mp4"]
    C & H --> VAL["validate_h5.py -> output/h5_video/*.mp4 + inspect"]
```

| Script | Role | Key Config |
| :--- | :--- | :--- |
| `process_pm25.py` | Parses daily/monthly zip archives to hourly CSVs; exports `load_station_coords()` & `resample_hourly()` | `ProcessConfig` (`years`, `raw_root`, `output_root`) |
| `get_iot.py` | Aggregates hourly CSVs into round-indexed 4D HDF5 grid (`[0, 500]` filter, dynamic P95 QC) | `GridIotConfig` (`csv_dir`, `output_h5`, `start_date`, `end_date`) |
| `visualize_pm25.py` | Shared Cartopy map/video helpers (`setup_map_ax`, `render_video_frames`) + monthly MP4 renderer | `VisConfig` (`data_dir`, `output_dir`, `fps`) |
| `validate_h5.py` | Inspects HDF5 metadata/QC (`inspect_h5`), renders CSV vs HDF5 MP4s; exports `plot_station_distribution()` helper | `ValidateConfig` (`h5_path`, `output_dir`, `station_fig`) |

## HDF5 Specification (`output/pm25_grid_2021_2025.h5`)

- **Grid**: lon `[120.0, 122.0]`, lat `[21.5, 25.5]` (WGS84), resolution `0.005°` (~500 m), shape `800 × 400`, `round((x - min) / 0.005)` indexing.
- **Physical Filter & QC**: raw observations filtered to `[0, 500]` µg/m³; dynamic QC threshold (`qc_threshold`) is the global P95 of intra-cell `max - min` across cells with `count >= 2` (`qc = 1.0` if `0 <= diff < qc_threshold`, `0.0` if failed, `NaN` if unobserved).

| Dataset | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `pm25` | `(T, 3, 800, 400)` | `float16` | LZF-compressed (chunk `(1, 3, 800, 400)`): ch0 `mean` (cell-averaged PM2.5 across valid sensors, µg/m³), ch1 `count` (valid sensors in cell), ch2 `qc` (`1.0`/`0.0`/`NaN`) |
| `timestamps` | `(T,)` | `bytes` (`S19`) | Hourly timestamps (`YYYY-MM-DD HH:00:00`, UTC+8) |
| `lat` | `(800,)` | `float32` | Cell-center latitudes (`21.5` to `25.495`, S→N) |
| `lon` | `(400,)` | `float32` | Cell-center longitudes (`120.0` to `121.995`, W→E) |

**Root Attributes**: `lat_range`, `lon_range`, `resolution`, `indexing`, `channels`, `qc_threshold`, `diff_p50`, `diff_p75`, `diff_p90`, `diff_p95`, `diff_count`.

<img src="assets/airbox_distribution.png" width="320" alt="Airbox Station Distribution" />

## Usage

```bash
pip install -r requirements.txt
python process_pm25.py            # 1. Raw zip archives -> output/iot_data/YYYY/pm25_hourly_YYYYMM.csv
python get_iot.py                 # 2. Hourly CSVs -> output/pm25_grid_2021_2025.h5
python validate_h5.py             # 3. Inspect HDF5 + render CSV-vs-HDF5 validation MP4s
python visualize_pm25.py          # 4. Render monthly PM2.5 MP4 videos
```

## Raw Data Sources & Expected Layout

| Source | Raw Format / Path | Notes |
| :--- | :--- | :--- |
| [Civil IoT Taiwan Historical Archive](https://history.colife.org.tw/#/) | `raw/YYYY/YYYYMM.zip` (monthly) or `raw/YYYY/YYYYMM/{prefix}YYYYMMDD.zip` (daily) | Supported prefixes: `moenviot_pm25_`, `moenv_micro_pm25_`, `epa_micro_pm25_` (contains `.csv`, `.csv.gz`, or nested `.zip`) |
| Station coordinates (included) | `MOENV_iot_station.csv` | `deviceId, lon, lat` (UTF-8-SIG) |
