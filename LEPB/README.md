# LEPB Air Quality Data Preprocessing

Data preprocessing pipeline for Taiwan Local Environmental Protection Bureau (LEPB) air quality monitoring stations across Taipei, Taoyuan, Taichung, and Kaohsiung.

## Architecture

```mermaid
%%{init: {'themeVariables': {'fontSize': '18px'}, 'flowchart': {'nodeSpacing': 16, 'rankSpacing': 28, 'padding': 10, 'wrappingWidth': 600}}}%%
flowchart TD
    M["local_sitecoor.csv"] --> P["preprocess_external.py"] & B["get_external.py"]
    R["raw/{taipei,taoyuan,taichung,kaohsiung}/"] --> P
    P --> C["output/external/2025/*.csv (26 stations)"]
    C --> B --> H["output/external_2025.h5 (T, N, 6)"]
```

| Script | Role | Key Config |
| :--- | :--- | :--- |
| `preprocess_external.py` | Parses municipal `.ods`/`.xlsx`/`.xls`/`.csv` files via `CITY_PARSERS` registry into uniform 24h station CSVs | `PreprocessConfig` (`year`, `raw_dir`, `site_csv`, `out_dir`) |
| `get_external.py` | Packs standardized CSVs + `local_sitecoor.csv` into an LZF-compressed sparse HDF5 tensor | `BuildExternalConfig` (`start_date`, `end_date`, `output_h5`) |

## HDF5 Specification (`output/external_2025.h5`)

| Dataset | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `data` | `(T, N, 6)` | `float32` | Hourly observations (LZF-compressed, NaN where missing) |
| `geo` | `(N, 2)` | `float32` | Station `(longitude, latitude)` in WGS84 |
| `timestamps` | `(T,)` | `bytes` | Hourly UTC+8 strings (`YYYYMMDDHH00`) |
| `columns` | `(6,)` | `bytes` | `PM2.5, PM10, O3, NO2, CO, SO2` |

## Usage

```bash
pip install -r requirements.txt
python preprocess_external.py   # 1. Standardize municipal files -> output/external/2025/*.csv
python get_external.py          # 2. Package sparse tensor -> output/external_2025.h5
```

## Raw Data Sources & Expected Layout

Place station coordinate metadata in `local_sitecoor.csv` (included in repo) and downloaded municipal archives under `raw/`:

| City | Raw Format / Path | Hourly Data Source | Station Coordinates |
| :--- | :--- | :--- | :--- |
| Taipei | `raw/taipei/*.ods` | [Taipei DEP](https://www.tldep.gov.taipei/Public/DownLoad/AqiHour.aspx) | [Station Intro](https://www.tldep.gov.taipei/Public/EnvMonitoring/Air_AutoStation_Intro.aspx) |
| Taoyuan | `raw/taoyuan/*.xlsx` | [Taoyuan DEP](https://tydep.tycg.gov.tw/cp.aspx?n=20016) | [Station Intro](https://tydep.tycg.gov.tw/cp.aspx?n=20016) |
| Taichung | `raw/taichung/<station>/**/*.xls` (tab-delimited Big5) | [Taichung EPB](https://taqm.epb.taichung.gov.tw/) | [Station Intro](https://taqm.epb.taichung.gov.tw/) |
| Kaohsiung | `raw/kaohsiung/<station>/**/*.csv` (CP950, per-pollutant) | [Kaohsiung EPB](https://lab.ksepb.kcg.gov.tw/kaqm/tw/HourlyData.aspx) | [Station Intro](https://lab.ksepb.kcg.gov.tw/kaqm/tw/b0202.aspx) |
