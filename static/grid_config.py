"""Shared WGS84 grid configuration, CRS transform, and HDF5 I/O utilities."""
import os
from dataclasses import dataclass

import h5py
import numpy as np
from pyproj import Transformer

@dataclass(frozen=True)
class GridConfig:
    """Shared Taiwan 0.005 deg (~500 m) regular WGS84 grid specification."""
    lon_min: float = 120.0  # Western longitude bound (deg)
    lon_max: float = 122.0  # Eastern longitude bound (deg)
    lat_min: float = 21.5   # Southern latitude bound (deg)
    lat_max: float = 25.5   # Northern latitude bound (deg)
    res: float = 0.005      # Grid spacing in degrees (~500 m)

    @property
    def height(self) -> int:
        """Number of latitude rows."""
        return int(round((self.lat_max - self.lat_min) / self.res))

    @property
    def width(self) -> int:
        """Number of longitude columns."""
        return int(round((self.lon_max - self.lon_min) / self.res))

GRID = GridConfig()

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw")
H5_DIR = os.path.join(BASE_DIR, "output")
VIS_DIR = os.path.join(BASE_DIR, "assets")
MINI_AREA_DIR = os.path.join(RAW_DIR, "mini_statistic_area")
COORDS_PATH = os.path.join(MINI_AREA_DIR, "codebase_coordinates.csv")
GML_PATH = os.path.join(MINI_AREA_DIR, "U0200_GML.gml")
LAND_DIR = os.path.join(RAW_DIR, "landuse")
POP_DIR = os.path.join(RAW_DIR, "population_density")
TEDS_DIR = os.path.join(RAW_DIR, "TEDS13")
DSM_DIR = os.path.join(RAW_DIR, "TW_DSM")

# Shared WGS84 grid constants (round-based indexing: cell i centered at MIN + i * RES)
LON_MIN, LON_MAX = GRID.lon_min, GRID.lon_max
LAT_MIN, LAT_MAX = GRID.lat_min, GRID.lat_max
RES, H, W = GRID.res, GRID.height, GRID.width
LATS = LAT_MIN + RES * np.arange(H)
LONS = LON_MIN + RES * np.arange(W)
EXTENT = [LONS[0] - RES / 2, LONS[-1] + RES / 2, LATS[0] - RES / 2, LATS[-1] + RES / 2]

# TWD97 TM2 Zone 121 (EPSG:3826) -> WGS84 (EPSG:4326)
TM2_TO_WGS84 = Transformer.from_crs("epsg:3826", "epsg:4326", always_xy=True)

def tm2_to_wgs84(x, y):
    """Transform TWD97 TM2 (EPSG:3826) coordinates to WGS84 (lon, lat)."""
    return TM2_TO_WGS84.transform(x, y)

def to_index(lon, lat):
    """Map WGS84 coordinates to grid indices; return (rows, cols, in-grid mask)."""
    r = np.round((np.asarray(lat) - LAT_MIN) / RES).astype(int)
    c = np.round((np.asarray(lon) - LON_MIN) / RES).astype(int)
    m = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    return r[m], c[m], m

def zscore(x, mask):
    """In-place Z-score over masked cells, NaN elsewhere; return (mean, std)."""
    mean, std = float(x[mask].mean()), float(x[mask].std())
    x[mask] = (x[mask] - mean) / (std if std > 0 else 1.0)
    x[~mask] = np.nan
    return mean, std

def write_h5(name: str, datasets: dict, attrs: dict = None) -> str:
    """Write datasets plus shared lat/lon axes to output/<name>; return path."""
    os.makedirs(H5_DIR, exist_ok=True)
    path = os.path.join(H5_DIR, name)
    with h5py.File(path, "w") as f:
        for k, v in datasets.items():
            f.create_dataset(k, data=v, compression="lzf")
        f.create_dataset("lat", data=LATS)
        f.create_dataset("lon", data=LONS)
        f.attrs.update(attrs or {})
    return path
