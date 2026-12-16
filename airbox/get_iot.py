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

class GridIotBuilder:
    """Rasterize hourly Airbox station CSVs into (T, 3, H, W) [mean, count, qc] HDF5."""

    def __init__(self, cfg: GridIotConfig = CONFIG):
        """Initialize grid geometry from configuration."""
        self.cfg = cfg
        self.lat_min, self.lat_max = cfg.lat_range
        self.lon_min, self.lon_max = cfg.lon_range
        self.res = cfg.res
        self.H = int(round((self.lat_max - self.lat_min) / self.res))
        self.W = int(round((self.lon_max - self.lon_min) / self.res))
        self.n_cells = self.H * self.W

    def build(self) -> Path:
        """Build the 4D HDF5 grid with dynamic P95 intra-cell range QC."""
        st_date = pd.to_datetime(self.cfg.start_date, format="%Y%m%d%H")
        ed_date = pd.to_datetime(self.cfg.end_date, format="%Y%m%d%H")
        timestamps = pd.date_range(start=st_date, end=ed_date, freq="h")
        time_index_map = {t: i for i, t in enumerate(timestamps)}
        total_hours = len(timestamps)

        months_needed = timestamps.to_period("M").unique().strftime("%Y%m")
        csv_files = [
            match
            for ym in months_needed
            for match in sorted(self.cfg.csv_dir.rglob(f"pm25_hourly_{ym}.csv"))
        ]
        assert csv_files, f"No matching CSV files found in {self.cfg.csv_dir} for months: {list(months_needed)}"

        self.cfg.output_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.cfg.output_h5, "w") as f:
            ds = f.create_dataset(
                "pm25", shape=(total_hours, 3, self.H, self.W), dtype=np.float16,
                chunks=(1, 3, self.H, self.W), compression="lzf", fillvalue=np.nan,
            )
            lats = (self.lat_min + self.res * np.arange(self.H, dtype=np.float64)).astype(np.float32)
            lons = (self.lon_min + self.res * np.arange(self.W, dtype=np.float64)).astype(np.float32)
            f.create_dataset("lat", data=lats)
            f.create_dataset("lon", data=lons)
            f.create_dataset("timestamps", data=timestamps.strftime("%Y-%m-%d %H:00:00").values.astype("S19"))
            f.attrs.update({
                "lat_range": [self.lat_min, self.lat_max],
                "lon_range": [self.lon_min, self.lon_max],
                "resolution": self.res,
                "indexing": "round",
                "channels": ["mean", "count", "qc"],
            })

            all_diffs = []
            for file in tqdm(csv_files, desc="Building HDF5 Grid"):
                df = pd.read_csv(file, parse_dates=["time"])
                df_valid = df[df["time"].between(st_date, ed_date) & df["PM2.5"].notna()]
                for t_val, sub_df in df_valid.groupby("time"):
                    t_idx = time_index_map.get(t_val)
                    if t_idx is None:
                        continue
                    r_idx = np.round((sub_df["lat"].values - self.lat_min) / self.res).astype(int)
                    c_idx = np.round((sub_df["lon"].values - self.lon_min) / self.res).astype(int)
                    in_grid = (r_idx >= 0) & (r_idx < self.H) & (c_idx >= 0) & (c_idx < self.W)
                    if not np.any(in_grid):
                        continue

                    flat_idx = r_idx[in_grid] * self.W + c_idx[in_grid]
                    pm_vals = sub_df["PM2.5"].values[in_grid].astype(np.float32)
                    has_obs = np.bincount(flat_idx, minlength=self.n_cells) > 0
                    val_mask = (pm_vals >= self.cfg.pm25_min) & (pm_vals <= self.cfg.pm25_max)
                    valid_idx, valid_pm = flat_idx[val_mask], pm_vals[val_mask]

                    counts = np.bincount(valid_idx, minlength=self.n_cells)
                    sums = np.bincount(valid_idx, weights=valid_pm, minlength=self.n_cells)
                    valid = counts > 0

                    grid_min = np.full(self.n_cells, np.inf, dtype=np.float32)
                    grid_max = np.full(self.n_cells, -np.inf, dtype=np.float32)
                    np.minimum.at(grid_min, valid_idx, valid_pm)
                    np.maximum.at(grid_max, valid_idx, valid_pm)

                    mean_grid = np.where(valid, sums / np.maximum(counts, 1), np.nan).astype(np.float16)
                    ds[t_idx, 0] = mean_grid.reshape(self.H, self.W)
                    ds[t_idx, 1] = counts.astype(np.float16).reshape(self.H, self.W)

                    multi_mask = counts >= 2
                    if np.any(multi_mask):
                        all_diffs.append(grid_max[multi_mask] - grid_min[multi_mask])

                    # Temporarily store intra-cell diff (-1 for all-invalid cells, NaN for unobserved cells)
                    cell_diff = np.where(~has_obs, np.nan, np.where(~valid, -1.0, grid_max - grid_min))
                    ds[t_idx, 2] = cell_diff.astype(np.float16).reshape(self.H, self.W)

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

            for i in tqdm(range(0, total_hours, self.cfg.qc_chunk_size), desc="Computing QC flags"):
                chunk_diff = ds[i : i + self.cfg.qc_chunk_size, 2]
                valid_diff = (chunk_diff >= 0) & (chunk_diff < qc_thresh)
                ds[i : i + self.cfg.qc_chunk_size, 2] = np.where(np.isnan(chunk_diff), np.nan, valid_diff.astype(np.float16))

        tqdm.write(f"Saved: {self.cfg.output_h5} ({total_hours}, 3, {self.H}, {self.W}) | QC P95: {qc_thresh:.2f}")
        return self.cfg.output_h5

if __name__ == "__main__":
    GridIotBuilder(CONFIG).build()
