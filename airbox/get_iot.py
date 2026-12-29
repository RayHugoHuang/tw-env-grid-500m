"""Aggregate hourly Airbox PM2.5 CSVs into a round-indexed 4D HDF5 raster grid."""
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class GridIotConfig:
    """Configuration for 4D Airbox PM2.5 HDF5 grid generation."""
    csv_dir: Path = BASE_DIR / "output/iot_data"                  # Root directory of pm25_hourly_YYYYMM.csv files
    output_h5: Path = BASE_DIR / "output/pm25_grid_2021_2025.h5"  # Output HDF5 file path
    start_date: str = "2021010100"                                # Start hour (YYYYMMDDHH)
    end_date: str = "2025123123"                                  # End hour (YYYYMMDDHH)
    lat_range: tuple = (21.5, 25.5)                               # Latitude bounds (deg)
    lon_range: tuple = (120.0, 122.0)                             # Longitude bounds (deg)
    res: float = 0.005                                            # Grid resolution in degrees (~500 m)
    pm25_min: float = 0.0                                         # Lower physical filter bound (ug/m3)
    pm25_max: float = 500.0                                       # Upper physical filter bound (ug/m3)
    qc_chunk_size: int = 500                                      # Timesteps per chunk during QC flag pass

CONFIG = GridIotConfig()

def run(cfg: GridIotConfig = CONFIG) -> Path:
    """Rasterize hourly Airbox station CSVs into (T, 3, H, W) [mean, count, qc] HDF5 with dynamic P95 QC."""
    lat_min, lat_max = cfg.lat_range
    lon_min, lon_max = cfg.lon_range
    h = int(round((lat_max - lat_min) / cfg.res))
    w = int(round((lon_max - lon_min) / cfg.res))
    n_cells = h * w

    st_date = pd.to_datetime(cfg.start_date, format="%Y%m%d%H")
    ed_date = pd.to_datetime(cfg.end_date, format="%Y%m%d%H")
    timestamps = pd.date_range(start=st_date, end=ed_date, freq="h")
    time_index_map = {t: i for i, t in enumerate(timestamps)}
    total_hours = len(timestamps)

    months_needed = timestamps.to_period("M").unique().strftime("%Y%m")
    csv_files = [
        match
        for ym in months_needed
        for match in sorted(cfg.csv_dir.rglob(f"pm25_hourly_{ym}.csv"))
    ]
    assert csv_files, f"No matching CSV files found in {cfg.csv_dir} for months: {list(months_needed)}"

    # Reusable buffers avoid per-hour allocations and write all 3 channels in one HDF5 chunk cycle.
    frame = np.empty((3, h, w), dtype=np.float16)  # (3, H, W)
    grid_min = np.empty(n_cells, dtype=np.float32)
    grid_max = np.empty(n_cells, dtype=np.float32)

    cfg.output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(cfg.output_h5, "w") as f:
        ds = f.create_dataset(
            "pm25", shape=(total_hours, 3, h, w), dtype=np.float16,  # (T, 3, H, W)
            chunks=(1, 3, h, w), compression="lzf", fillvalue=np.nan,
        )
        lats = (lat_min + cfg.res * np.arange(h, dtype=np.float64)).astype(np.float32)
        lons = (lon_min + cfg.res * np.arange(w, dtype=np.float64)).astype(np.float32)
        f.create_dataset("lat", data=lats)
        f.create_dataset("lon", data=lons)
        f.create_dataset("timestamps", data=timestamps.strftime("%Y-%m-%d %H:00:00").to_numpy().astype("S19"))
        f.attrs.update({
            "lat_range": [lat_min, lat_max],
            "lon_range": [lon_min, lon_max],
            "resolution": cfg.res,
            "indexing": "round",
            "channels": ["mean", "count", "qc"],
        })

        all_diffs = []
        for file in tqdm(csv_files, desc="Building HDF5 Grid"):
            df = pd.read_csv(file, parse_dates=["time"])
            df_valid = df[df["time"].between(st_date, ed_date) & df["PM2.5"].notna()]
            for t_val, sub_df in df_valid.groupby("time"):
                if (t_idx := time_index_map.get(t_val)) is None:
                    continue
                r_idx = np.round((sub_df["lat"].to_numpy() - lat_min) / cfg.res).astype(int)  # Cell-center rounding
                c_idx = np.round((sub_df["lon"].to_numpy() - lon_min) / cfg.res).astype(int)
                in_grid = (r_idx >= 0) & (r_idx < h) & (c_idx >= 0) & (c_idx < w)
                if not np.any(in_grid):
                    continue

                flat_idx = r_idx[in_grid] * w + c_idx[in_grid]
                pm_vals = sub_df["PM2.5"].to_numpy()[in_grid].astype(np.float32)
                has_obs = np.bincount(flat_idx, minlength=n_cells) > 0  # Any raw reading (even out-of-range)
                val_mask = (pm_vals >= cfg.pm25_min) & (pm_vals <= cfg.pm25_max)
                valid_idx, valid_pm = flat_idx[val_mask], pm_vals[val_mask]

                counts = np.bincount(valid_idx, minlength=n_cells)
                sums = np.bincount(valid_idx, weights=valid_pm, minlength=n_cells)
                valid = counts > 0

                grid_min.fill(np.inf)
                grid_max.fill(-np.inf)
                np.minimum.at(grid_min, valid_idx, valid_pm)
                np.maximum.at(grid_max, valid_idx, valid_pm)

                multi_mask = counts >= 2
                if np.any(multi_mask):
                    all_diffs.append(grid_max[multi_mask] - grid_min[multi_mask])

                # Temporarily store intra-cell diff (-1 for all-invalid cells, NaN for unobserved cells)
                cell_diff = np.where(~has_obs, np.nan, np.where(~valid, -1.0, grid_max - grid_min))
                frame[0] = np.where(valid, sums / np.maximum(counts, 1), np.nan).astype(np.float16).reshape(h, w)  # ch0: mean
                frame[1] = counts.astype(np.float16).reshape(h, w)                                                 # ch1: count
                frame[2] = cell_diff.astype(np.float16).reshape(h, w)                                              # ch2: diff->QC
                ds[t_idx] = frame

        concat_diffs = np.concatenate(all_diffs) if all_diffs else np.array([], dtype=np.float32)
        p50, p75, p90, p95 = (
            np.percentile(concat_diffs, [50, 75, 90, 95]) if len(concat_diffs) > 0 else (0.0, 0.0, 0.0, 0.0)
        )
        qc_thresh = float(p95)
        f.attrs.update({
            "qc_threshold": qc_thresh,
            "diff_p50": float(p50),
            "diff_p75": float(p75),
            "diff_p90": float(p90),
            "diff_p95": float(p95),
            "diff_count": int(len(concat_diffs)),
        })

        for i in tqdm(range(0, total_hours, cfg.qc_chunk_size), desc="Computing QC flags"):
            chunk_diff = ds[i : i + cfg.qc_chunk_size, 2]
            valid_diff = (chunk_diff >= 0) & (chunk_diff < qc_thresh)  # 1.0 if pass, 0.0 if >=P95 or all-invalid (-1)
            ds[i : i + cfg.qc_chunk_size, 2] = np.where(np.isnan(chunk_diff), np.nan, valid_diff.astype(np.float16))

    tqdm.write(f"Saved: {cfg.output_h5} ({total_hours}, 3, {h}, {w}) | QC P95: {qc_thresh:.2f}")
    return cfg.output_h5

if __name__ == "__main__":
    run()
