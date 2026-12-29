"""Grid CWA CODiS hourly Parquet observations into a South-to-North land-masked (T, C, H, W) HDF5 tensor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py, shapely
import cartopy.io.shapereader as shpreader
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.spatial import KDTree
from shapely.ops import unary_union
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
ALL_CHANNELS: Tuple[str, ...] = ("Tx", "RH", "StnPres", "U", "V", "Precp", "GloblRad")
DEG_TO_KM = 111.32  # Mean meridian length per degree of latitude (km)

@dataclass(frozen=True)
class GridConfig:
    """User-editable settings for (T, C, H, W) HDF5 tensor generation."""
    parquet_dir: Path = BASE_DIR / "output/parquet"                # Directory with yearly Parquet & station_meta.parquet
    output_h5: Path = BASE_DIR / "output/cwa_grid_2021_2025.h5"    # Output single HDF5 file path (float16)
    channels: Tuple[str, ...] = ("Tx", "RH", "StnPres", "U", "V")  # Output channels (set ALL_CHANNELS for 7ch)
    start_date: str = "2021-01-01"                                 # Inclusive start date (YYYY-MM-DD)
    end_date: str = "2025-12-31"                                   # Inclusive end date (YYYY-MM-DD)
    lat_min: float = 21.5                                          # Southern boundary (degrees N)
    lat_max: float = 25.5                                          # Northern boundary (degrees N)
    lon_min: float = 120.0                                         # Western boundary (degrees E)
    lon_max: float = 122.0                                         # Eastern boundary (degrees E)
    height: int = 800                                              # Grid rows along latitude (H, South-to-North)
    width: int = 400                                               # Grid columns along longitude (W, West-to-East)
    idw_k: int = 10                                                # Target number of valid nearest stations per pixel
    idw_pool_k: int = 48                                           # Candidate pool size to skip offline stations
    idw_power: float = 2.0                                         # Inverse-distance exponent (p in 1 / (d^p + s^p))
    idw_smooth_km: float = 2.0                                     # Smoothing radius s in km (0.0 = raw IDW)
    max_dist_km: Optional[float] = None                            # Optional search radius cap in km; None = unlimited
    land_only: bool = True                                         # True to interpolate land pixels only (ocean = NaN)
    compression: Optional[str] = "lzf"                             # HDF5 compression ("gzip", "lzf", or None)
    compression_opts: int = 1                                      # Gzip level (used when compression == "gzip")
    shuffle: bool = True                                           # Byte-shuffle filter for float16 compression
    overwrite: bool = False                                        # True to rebuild HDF5 from scratch; False to resume

CONFIG = GridConfig()

@njit(parallel=True)
def idw_interpolate(values: np.ndarray, indices: np.ndarray, weights: np.ndarray, target_k: int, out: np.ndarray) -> None:
    """Interpolate 1D station values using the first target_k non-NaN nearest candidates."""
    n_pts, pool_k = indices.shape
    for i in prange(n_pts):
        num, den, used = 0.0, 0.0, 0
        for j in range(pool_k):
            w = weights[i, j]
            if w <= 0.0:
                continue
            v = values[indices[i, j]]
            if not np.isnan(v):
                num += v * w
                den += w
                used += 1
                if used == target_k:
                    break
        out[i] = num / den if den > 0.0 else np.nan

def to_km_xy(lats: np.ndarray, lons: np.ndarray, cos_lat: float) -> np.ndarray:
    """Project (lat, lon) degree arrays into isotropic kilometer (y, x) coordinates."""
    return np.column_stack((lats * DEG_TO_KM, lons * DEG_TO_KM * cos_lat)).astype(np.float64)

def build_grid(cfg: GridConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Create South-to-North lat (H,), West-to-East lon (W,), land_mask (H, W), active km coords (N, 2), and cos_lat."""
    res_lat = (cfg.lat_max - cfg.lat_min) / cfg.height
    res_lon = (cfg.lon_max - cfg.lon_min) / cfg.width
    lats = (cfg.lat_min + res_lat * np.arange(cfg.height, dtype=np.float64)).astype(np.float32)
    lons = (cfg.lon_min + res_lon * np.arange(cfg.width, dtype=np.float64)).astype(np.float32)
    lon_g, lat_g = np.meshgrid(lons, lats)
    cos_lat = float(np.cos(np.deg2rad(0.5 * (cfg.lat_min + cfg.lat_max))))  # Mid-latitude lon scaling factor

    if cfg.land_only:
        shp = shpreader.natural_earth(resolution="10m", category="physical", name="land")
        bbox = shapely.box(cfg.lon_min, cfg.lat_min, cfg.lon_max, cfg.lat_max)
        geoms = [g.intersection(bbox) for g in shpreader.Reader(shp).geometries() if g.intersects(bbox)]
        land_mask = shapely.contains_xy(unary_union(geoms), lon_g, lat_g)
    else:
        land_mask = np.ones((cfg.height, cfg.width), dtype=bool)

    active = land_mask.ravel()
    active_pts = to_km_xy(lat_g.ravel()[active], lon_g.ravel()[active], cos_lat)  # (N_active, 2)
    return lats, lons, land_mask, active_pts, cos_lat

def load_station_coords(parquet_dir: Path) -> pd.DataFrame:
    """Load valid station coordinates indexed by station_id from station_meta.parquet."""
    meta = pd.read_parquet(parquet_dir / "station_meta.parquet", columns=["station_id", "lat", "lon"])
    meta["station_id"] = meta["station_id"].astype(str).str.strip()
    meta = meta.dropna(subset=["lat", "lon"]).drop_duplicates(subset=["station_id"])
    return meta.set_index("station_id")[["lat", "lon"]]

def precompute_year_trees(df: pd.DataFrame, coords: pd.DataFrame, active_pts: np.ndarray,
                            cos_lat: float, cfg: GridConfig) -> Dict[str, Tuple[Dict[str, int], np.ndarray, np.ndarray]]:
    """Build per-channel k-NN candidate pools using only stations active in the given DataFrame."""
    smooth_term = np.power(cfg.idw_smooth_km, cfg.idw_power) + 1e-6  # Avoid 0/0 when d=0 and s=0
    pool_target = max(cfg.idw_k, cfg.idw_pool_k)
    result: Dict[str, Tuple[Dict[str, int], np.ndarray, np.ndarray]] = {}

    for ch in cfg.channels:
        if ch not in df.columns:
            continue
        sids = sorted(s for s in df.loc[df[ch].notna(), "station_id"].unique() if s in coords.index)
        if not sids:
            continue
        sub = coords.loc[sids]
        st_pts = to_km_xy(sub["lat"].to_numpy(), sub["lon"].to_numpy(), cos_lat)
        k = min(pool_target, len(sids))
        dists, idxs = KDTree(st_pts).query(active_pts, k=k, workers=-1)
        if k == 1:
            dists, idxs = dists[:, None], idxs[:, None]

        weights = 1.0 / (np.power(dists, cfg.idw_power) + smooth_term)
        if cfg.max_dist_km is not None:
            weights = np.where(dists <= cfg.max_dist_km, weights, 0.0)
        result[ch] = ({s: i for i, s in enumerate(sids)}, idxs.astype(np.int32), weights.astype(np.float32))
    return result

def compute_wind_uv(ws: np.ndarray, wd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert wind speed and meteorological direction (from-direction, deg) to (U, V) vectors."""
    rad = np.deg2rad(wd)
    calm = ws == 0.0  # Guard against NaN wind direction on calm hours
    u = np.where(calm, 0.0, -ws * np.sin(rad)).astype(np.float32)  # +East (from-deg -> flow vector)
    v = np.where(calm, 0.0, -ws * np.cos(rad)).astype(np.float32)  # +North
    return u, v

def open_or_create_h5(cfg: GridConfig, ts: pd.DatetimeIndex, lats: np.ndarray, lons: np.ndarray, mask: np.ndarray) -> h5py.File:
    """Create a new (T, C, H, W) HDF5 file or reopen an existing one for resume."""
    cfg.output_h5.parent.mkdir(parents=True, exist_ok=True)
    n_time, n_ch = len(ts), len(cfg.channels)

    if cfg.output_h5.exists() and not cfg.overwrite:
        hf = h5py.File(cfg.output_h5, "r+")
        assert hf["data"].shape == (n_time, n_ch, cfg.height, cfg.width), "Existing HDF5 shape mismatch"
        assert [c.decode("ascii") for c in hf["channels"][:]] == list(cfg.channels), "Existing HDF5 channels mismatch"
        return hf

    hf = h5py.File(cfg.output_h5, "w")
    ds_kwargs: Dict[str, object] = {
        "shape": (n_time, n_ch, cfg.height, cfg.width),
        "dtype": np.float16,
        "chunks": (1, n_ch, cfg.height, cfg.width),
        "compression": cfg.compression,
        "shuffle": cfg.shuffle,
        "fillvalue": np.float16(np.nan),
    }
    if cfg.compression == "gzip":
        ds_kwargs["compression_opts"] = cfg.compression_opts
    hf.create_dataset("data", **ds_kwargs)
    hf.create_dataset("written", data=np.zeros(n_time, dtype=np.bool_))
    ts_bytes = np.array([t.strftime("%Y-%m-%dT%H:%M:%S").encode("ascii") for t in ts], dtype="S19")
    hf.create_dataset("timestamps", data=ts_bytes, compression="gzip")
    hf.create_dataset("channels", data=np.array([c.encode("ascii") for c in cfg.channels], dtype="S16"))
    hf.create_dataset("lat", data=lats)
    hf.create_dataset("lon", data=lons)
    hf.create_dataset("land_mask", data=mask, compression=cfg.compression)
    hf.attrs.update({
        "layout": "TCHW",
        "crs": "EPSG:4326",
        "lat_order": "south_to_north",
        "idw_k": cfg.idw_k,
        "idw_pool_k": cfg.idw_pool_k,
        "idw_power": cfg.idw_power,
        "idw_smooth_km": cfg.idw_smooth_km,
        "land_only": cfg.land_only,
        "max_dist_km": -1.0 if cfg.max_dist_km is None else float(cfg.max_dist_km),
    })
    return hf

def run(cfg: GridConfig = CONFIG) -> Path:
    """Grid hourly Parquet files into a single (T, C, H, W) float16 HDF5 dataset."""
    t_start, t_end = pd.Timestamp(f"{cfg.start_date} 00:00:00"), pd.Timestamp(f"{cfg.end_date} 23:00:00")
    assert t_start <= t_end, "start_date must be <= end_date"
    assert cfg.channels, "channels must not be empty"

    timestamps = pd.date_range(t_start, t_end, freq="1h")
    ts_to_idx = {ts: i for i, ts in enumerate(timestamps)}
    ts_filters = [("timestamp", ">=", t_start), ("timestamp", "<=", t_end)]

    # Include previous year if present so YYYY-01-01 00:00:00 (from Dec 31 23:59) is captured.
    years = range(t_start.year - 1, t_end.year + 1)
    pq_files = [p for yr in years if (p := cfg.parquet_dir / f"codis_hourly_{yr}.parquet").exists()]
    assert pq_files, f"No codis_hourly_{{year}}.parquet found in {cfg.parquet_dir}"

    coords = load_station_coords(cfg.parquet_dir)
    lats, lons, land_mask, active_pts, cos_lat = build_grid(cfg)
    active_flat = np.flatnonzero(land_mask.ravel())
    active_buf = np.full(len(active_flat), np.nan, dtype=np.float32)               # (N_active,)
    frame_buf = np.full((len(cfg.channels), cfg.height * cfg.width), np.nan, dtype=np.float16)  # (C, H*W)

    with open_or_create_h5(cfg, timestamps, lats, lons, land_mask) as hf:
        data_ds, written_ds = hf["data"], hf["written"]
        written = written_ds[:]

        for pq_path in pq_files:
            df = pd.read_parquet(pq_path, filters=ts_filters)
            if df.empty:
                continue
            if "WS" in df.columns and "WD" in df.columns:
                df["U"], df["V"] = compute_wind_uv(df["WS"].to_numpy(np.float32), df["WD"].to_numpy(np.float32))

            # Build per-year KDTree so newly opened/retired stations never starve older/newer years.
            trees = precompute_year_trees(df, coords, active_pts, cos_lat, cfg)
            ch_pos: Dict[str, np.ndarray] = {
                ch: df["station_id"].map(trees[ch][0]).fillna(-1).to_numpy(dtype=np.int32)
                for ch in cfg.channels if ch in trees
            }
            ch_arrs: Dict[str, np.ndarray] = {ch: df[ch].to_numpy(dtype=np.float32) for ch in ch_pos}

            ts_vals = df["timestamp"].to_numpy()
            change_idx = np.flatnonzero(ts_vals[1:] != ts_vals[:-1]) + 1  # Hour-slice boundaries (sorted Parquet)
            starts = np.concatenate(([0], change_idx))
            ends = np.concatenate((change_idx, [len(ts_vals)]))

            for s_i, e_i in tqdm(zip(starts, ends), total=len(starts), desc=f"Gridding {pq_path.name}", unit="hr"):
                t_idx = ts_to_idx.get(pd.Timestamp(ts_vals[s_i]))
                if t_idx is None or written[t_idx]:
                    continue

                frame_buf.fill(np.float16(np.nan))
                for c_idx, ch in enumerate(cfg.channels):
                    if ch not in ch_pos:
                        continue
                    sid_to_idx, nn_idx, nn_w = trees[ch]
                    vals = np.full(len(sid_to_idx), np.nan, dtype=np.float32)
                    pos = ch_pos[ch][s_i:e_i]
                    valid = pos >= 0
                    vals[pos[valid]] = ch_arrs[ch][s_i:e_i][valid]
                    idw_interpolate(vals, nn_idx, nn_w, cfg.idw_k, active_buf)
                    frame_buf[c_idx, active_flat] = active_buf.astype(np.float16)

                data_ds[t_idx] = frame_buf.reshape(len(cfg.channels), cfg.height, cfg.width)  # (C, H, W)
                written_ds[t_idx] = True
                written[t_idx] = True

    print(f"Saved HDF5 grid to {cfg.output_h5}")
    return cfg.output_h5

if __name__ == "__main__":
    run()
