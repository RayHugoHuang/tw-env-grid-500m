# Taiwan Static Gridded Features (Land Use, Population, Emissions, DSM)

Geospatial pipelines that convert Taiwan's static geographic and statistical datasets into HDF5 arrays on one shared regular WGS84 grid (`120–122°E`, `21.5–25.5°N`, `0.005°`, `800 × 400`).

---

## 1. Overview & Data Flow

```mermaid
%%{init: {'themeVariables': {'fontSize': '18px'}, 'flowchart': {'nodeSpacing': 16, 'rankSpacing': 28, 'padding': 10, 'wrappingWidth': 600}}}%%
flowchart TD
    CFG["grid_config.py"] --> D & E & F
    A["raw/mini_statistic_area/U0200_GML.gml"] -->|parse_gml.py| B["raw/mini_statistic_area/codebase_coordinates.csv"]
    L["raw/landuse/*.csv"] --> D["build_grid_h5.py"] --> H1["output/landuse_pop.h5"]
    P["raw/population_density/*.csv"] --> D
    B --> D
    T["raw/TEDS13/*.dbf"] --> E["get_TEDS.py"] --> H2["output/TEDS13.h5"]
    M["raw/TW_DSM/**/*100MDSM/*.grd"] --> F["process_dsm.py"] --> H3["output/dsm_500m.h5"]
    H1 & H2 & H3 -->|verify_h5.py| V["assets/*.png"]
```

---

## 2. Repository Structure

| File / Path | Purpose |
| :--- | :--- |
| `main.py` | Unified pipeline runner (`--steps gml landuse_pop teds dsm verify all`) |
| `grid_config.py` | Single source of truth: `GridConfig`, `TM2_TO_WGS84`, `EXTENT`, `to_index()`, `zscore()`, `write_h5()` |
| `parse_gml.py` | Streams SEGIS GML boundaries and exports TM2 + WGS84 centroids |
| `build_grid_h5.py` | Area-weighted land use (9 categories) + population density -> `output/landuse_pop.h5` |
| `get_TEDS.py` | TEDS 13 emission inventory (8 pollutants) -> `output/TEDS13.h5` |
| `process_dsm.py` | Streaming MOI 100 m DSM `.grd` binning -> `output/dsm_500m.h5` |
| `verify_h5.py` | Shape checks for all HDF5 outputs + renders all 4 visualization PNGs under `assets/` |
| `raw/` | Raw downloaded datasets (`mini_statistic_area/`, `landuse/`, `population_density/`, `TEDS13/`, `TW_DSM/`) |
| `output/` | Generated HDF5 grids (`landuse_pop.h5`, `TEDS13.h5`, `dsm_500m.h5`) |
| `assets/` | Generated verification figures (`*.png`) |

---

## 3. Dataset Specifications

### Shared Spatial Grid (`grid_config.py`)
- **Bounding box**: lon `[120.0, 122.0]`, lat `[21.5, 25.5]` (WGS84), resolution `0.005°` (~500 m), shape `800 × 400`
- **Indexing**: `round((x - min) / 0.005)`; cell `i` is centered at `min + i × 0.005`
- Every HDF5 written via `write_h5()` stores feature datasets with LZF compression and appends uncompressed `lat (800,)` and `lon (400,)` (`float64`).

### `output/landuse_pop.h5`
| Dataset | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `land_use` | `(800, 400, 9)` | `float32` | Area ratio (0–1) per category, NaN where 0 |
| `land_use_mask` | `(800, 400, 9)` | `bool` | Valid land use cells |
| `pop_density` | `(800, 400)` | `float32` | Area-weighted population density, Z-score |
| `pop_mask` | `(800, 400)` | `bool` | Populated cells |

Attributes: `pop_mean`, `pop_std`. Channels: L01 Agriculture, L02 Forest, L03 Transportation, L04 Water conservancy, L05 Built-up, L06 Public facilities, L07 Recreation, L08 Salt & mining, L09 Others.

<img src="assets/land_use_visualization.png" width="620" alt="9-Category Land Use Ratios" />

### `output/TEDS13.h5`
| Dataset | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `TEDS` | `(800, 400, 8)` | `float32` | Summed emissions from all source types, Z-score per pollutant |
| `TEDS_mask` | `(800, 400, 8)` | `bool` | Cells with positive emission |

Attributes: `pollutants` (`TSP,PM,PM25,SOX,NOX,THC,NMHC,CO`), `mean`, `std`. Uses `WGS84_E/WGS84_N` when present, otherwise `UTME/UTMN` (EPSG:3826).

<img src="assets/TEDS13_visualization.png" width="680" alt="TEDS 13 Emission Z-Scores" />

### `output/dsm_500m.h5`
| Dataset | Shape | Type | Description |
| :--- | :--- | :--- | :--- |
| `elevation` | `(800, 400)` | `float32` | Area-averaged surface height (m) via streaming grid binning, 0 outside data |

Attributes: `description`, `min_lon`, `max_lon`, `min_lat`, `max_lat`, `fill_value`.

<img src="assets/dsm_500m_visualization.png" width="480" alt="500 m DSM Elevation" />

---

## 4. Usage

```bash
pip install -r requirements.txt
python main.py                  # Runs landuse_pop, teds, verify
python main.py --steps all      # Runs gml, landuse_pop, teds, dsm, verify
python main.py --steps dsm verify
```

---

## 5. Raw Data Sources

| Dataset | Provider | Raw Format / Path | Reference Year |
| :--- | :--- | :--- | :--- |
| **Boundary geometry** | [MOI SEGIS](https://segis.moi.gov.tw/STATCloud/QueryInterfaceView?COL=N%252bp6W%252feP5hda4lQKc6ZUnA%253d%253d) | GML (`raw/mini_statistic_area/U0200_GML.gml`) | - |
| **Land use** | [MOI SEGIS](https://segis.moi.gov.tw/STATCloud/QueryInterface) | CSV (`raw/landuse/*.csv`) | 2024 (ROC 113) |
| **Population density** | [MOI SEGIS](https://segis.moi.gov.tw/STATCloud/QueryInterface) | CSV (`raw/population_density/*.csv`) | 2024.12 |
| **TEDS 13** | [MOENV](https://air.moenv.gov.tw/envtopics/AirQuality_6.aspx) | DBF (`raw/TEDS13/*.dbf`) | 2023 (ROC 112) |
| **DSM (100 m)** | [MOI](https://data.gov.tw/dataset/7507) | GRD (`raw/TW_DSM/**/*100MDSM/*.grd`) | 2005–2006 |
