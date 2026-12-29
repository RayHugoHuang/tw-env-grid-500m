# Taiwan Multi-Source Environmental Grid Pipeline

Unified data pipelines building Taiwan meteorological, micro-sensor PM2.5, municipal air-quality, and static geospatial datasets on one shared regular WGS84 grid (`120.0–122.0°E`, `21.5–25.5°N`, `0.005°` / ~500 m, `800 × 400`, S→N).

## Architecture Overview

```mermaid
%%{init: {'themeVariables': {'fontSize': '18px'}, 'flowchart': {'nodeSpacing': 16, 'rankSpacing': 28, 'padding': 10, 'wrappingWidth': 600}}}%%
flowchart LR
    CWA["CWA/ (CODiS API + Open-Meteo)"] --> H1["CWA/output/cwa_grid_2021_2025.h5 (T, 5, 800, 400)"]
    AB["airbox/ (MOENV IoT PM2.5)"] --> H2["airbox/output/pm25_grid_2021_2025.h5 (T, 3, 800, 400)"]
    LEPB["LEPB/ (Municipal AQI Stations)"] --> H3["LEPB/output/external_2025.h5 (T, 26, 6)"]
    ST["static/ (SEGIS + TEDS13 + DSM)"] --> H4["static/output/{landuse_pop,TEDS13,dsm_500m}.h5"]
```

## Subprojects

Every subproject follows the same standalone layout (`*.py` + metadata CSV in root, `raw/` for downloaded sources, `output/` for generated HDF5/intermediate files, `assets/` for README figures):

| Subproject | Domain | Primary Output | Data Shape |
| :--- | :--- | :--- | :--- |
| [`CWA/`](./CWA/README.md) | Hourly surface meteorology (5ch default / 7ch optional) + 72h NWP error profiling | `CWA/output/cwa_grid_2021_2025.h5` | `(T, 5, 800, 400)` |
| [`airbox/`](./airbox/README.md) | MOENV/Civil IoT micro-sensor PM2.5 (`mean, count, qc`) | `airbox/output/pm25_grid_2021_2025.h5` | `(T, 3, 800, 400)` |
| [`LEPB/`](./LEPB/README.md) | 26 municipal EPB stations (Taipei, Taoyuan, Taichung, Kaohsiung) | `LEPB/output/external_2025.h5` | `(T, 26, 6)` |
| [`static/`](./static/README.md) | Land use (9ch), population density, TEDS13 emissions (8ch), 500 m DSM | `static/output/{landuse_pop,TEDS13,dsm_500m}.h5` | `(800, 400, 9)` / `(800, 400, 8)` / `(800, 400)` |

## Shared Spatial Grid Specification

- **Coordinate Reference System (CRS)**: WGS84 (`EPSG:4326`)
- **Bounds**: longitude `[120.0, 122.0]`, latitude `[21.5, 25.5]`, resolution `0.005°` (~500 m)
- **Shape**: `800 × 400` (`lat` S→N, `lon` W→E)
- **Indexing**: `round((x - min) / 0.005)` with cell `i` centered at `min + i × 0.005`
- **Time axis**: hourly UTC+8 (`2021–2025` for `CWA`/`airbox`; `2025` for `LEPB`)

## Quick Start

```bash
pip install -r requirements.txt
```

Run any script from either the repository root (`python <source>/<script>.py`) or inside its own subproject directory; all default paths resolve relative to each script's directory.

## Data Sources & Raw Input Paths

<table>
  <thead>
    <tr>
      <th>Subproject</th>
      <th>Dataset</th>
      <th>Raw Path / Format</th>
      <th>Source / Reference</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3"><strong><code>CWA/</code></strong></td>
      <td>Hourly observations</td>
      <td>Automated via API (<code>weather_sta_list.csv</code> included)</td>
      <td><a href="https://codis.cwa.gov.tw/StationData">CWA CODiS</a> · <a href="https://github.com/Raingel/historical_weather">Raingel/historical_weather</a></td>
    </tr>
    <tr>
      <td>72h forecast profiling</td>
      <td>Automated via API</td>
      <td><a href="https://open-meteo.com/en/docs/previous-runs-api">Open-Meteo Previous Runs</a> · <a href="https://doi.org/10.5281/zenodo.7970649">Zippenfenig (2023)</a></td>
    </tr>
    <tr>
      <td>Coastline &amp; land mask</td>
      <td>Automated via Cartopy</td>
      <td><a href="https://www.naturalearthdata.com/">Natural Earth 10m</a></td>
    </tr>
    <tr>
      <td><strong><code>airbox/</code></strong></td>
      <td>Micro-sensor PM2.5</td>
      <td><code>airbox/raw/YYYY/YYYYMM.zip</code> or <code>.../{prefix}YYYYMMDD.zip</code></td>
      <td><a href="https://history.colife.org.tw/#/">Civil IoT Taiwan Historical Archive</a></td>
    </tr>
    <tr>
      <td rowspan="4"><strong><code>LEPB/</code></strong></td>
      <td>Taipei</td>
      <td><code>LEPB/raw/taipei/*.ods</code></td>
      <td><a href="https://www.tldep.gov.taipei/Public/DownLoad/AqiHour.aspx">Taipei DEP</a></td>
    </tr>
    <tr>
      <td>Taoyuan</td>
      <td><code>LEPB/raw/taoyuan/*.xlsx</code></td>
      <td><a href="https://tydep.tycg.gov.tw/cp.aspx?n=20016">Taoyuan DEP</a></td>
    </tr>
    <tr>
      <td>Taichung</td>
      <td><code>LEPB/raw/taichung/&lt;sta&gt;/**/*.xls</code></td>
      <td><a href="https://taqm.epb.taichung.gov.tw/">Taichung EPB</a></td>
    </tr>
    <tr>
      <td>Kaohsiung</td>
      <td><code>LEPB/raw/kaohsiung/&lt;sta&gt;/**/*.csv</code></td>
      <td><a href="https://lab.ksepb.kcg.gov.tw/kaqm/tw/HourlyData.aspx">Kaohsiung EPB</a></td>
    </tr>
    <tr>
      <td rowspan="3"><strong><code>static/</code></strong></td>
      <td>SEGIS (GML / Land / Pop)</td>
      <td><code>static/raw/mini_statistic_area/U0200_GML.gml</code>, <code>landuse/*.csv</code>, <code>population_density/*.csv</code></td>
      <td><a href="https://segis.moi.gov.tw/STATCloud/QueryInterface">MOI SEGIS</a></td>
    </tr>
    <tr>
      <td>TEDS 13 emissions</td>
      <td><code>static/raw/TEDS13/*.dbf</code></td>
      <td><a href="https://air.moenv.gov.tw/envtopics/AirQuality_6.aspx">MOENV TEDS 13</a></td>
    </tr>
    <tr>
      <td>100 m DSM</td>
      <td><code>static/raw/TW_DSM/**/*100MDSM/*.grd</code></td>
      <td><a href="https://data.gov.tw/dataset/7507">MOI 100 m DSM</a></td>
    </tr>
  </tbody>
</table>

## License

MIT — see [LICENSE](./LICENSE).
