"""Aggregate standardized LEPB station CSVs into a compressed (T, N, C) HDF5 tensor."""
import glob, os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from preprocess_external import FEATURES, NA_VALUES

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class BuildExternalConfig:
    """Configuration for LEPB sparse tensor HDF5 packaging."""
    site_csv: str = str(BASE_DIR / "local_sitecoor.csv")       # Station coordinate metadata CSV
    root_dir: str = str(BASE_DIR / "output/external")          # Root directory containing standardized station CSVs
    output_h5: str = str(BASE_DIR / "output/external_2025.h5") # Output HDF5 file path
    start_date: str = "2025010100"                             # Start hour (YYYYMMDDHH, UTC+8)
    end_date: str = "2025123123"                               # End hour (YYYYMMDDHH, UTC+8)
    lat_range: tuple = (21.5, 25.5)                            # Valid latitude bounds (deg)
    lon_range: tuple = (120.0, 122.0)                          # Valid longitude bounds (deg)
    features: tuple = FEATURES                                 # Target pollutant channel order
    na_values: tuple = NA_VALUES                               # Missing-value sentinel tokens

CONFIG = BuildExternalConfig()

class SparseTargetBuilder:
    """Build LZF-compressed (T, N, C) sparse station tensor HDF5 from standardized CSVs."""

    def __init__(self, cfg: BuildExternalConfig = CONFIG):
        """Initialize spatial bounds and feature index lookup."""
        self.cfg = cfg
        self.lat_min, self.lat_max = cfg.lat_range
        self.lon_min, self.lon_max = cfg.lon_range
        self.feature_map = {f: i for i, f in enumerate(cfg.features)}

    def build(self) -> str:
        """Read station CSVs, pack into (T, N, C) tensor, and write HDF5."""
        df_site = pd.read_csv(self.cfg.site_csv, encoding="utf-8-sig")
        lons = df_site["longitude"].astype(float).values
        lats = df_site["latitude"].astype(float).values
        names = df_site["sitename"].astype(str).values

        valid = (lons >= self.lon_min) & (lons <= self.lon_max) & (lats >= self.lat_min) & (lats <= self.lat_max)
        station_coords = np.column_stack((lons[valid], lats[valid])).astype(np.float32)
        station_map = {name: i for i, name in enumerate(names[valid])}
        num_stations = len(station_coords)
        assert num_stations > 0, f"No valid stations within bounds in {self.cfg.site_csv}"
        print(f"Valid stations: {num_stations}")

        timestamps = pd.date_range(
            pd.to_datetime(self.cfg.start_date, format="%Y%m%d%H"),
            pd.to_datetime(self.cfg.end_date, format="%Y%m%d%H"),
            freq="h",
        )
        time_index_map = {t: i for i, t in enumerate(timestamps.strftime("%Y%m%d%H"))}
        tensor = np.full((len(timestamps), num_stations, len(self.cfg.features)), np.nan, dtype=np.float32)

        csv_files = sorted(glob.glob(os.path.join(self.cfg.root_dir, "**", "*.csv"), recursive=True))
        assert csv_files, f"No CSV files found under {self.cfg.root_dir}"
        na_vals = list(self.cfg.na_values)

        for fpath in csv_files:
            st_name = os.path.splitext(os.path.basename(fpath))[0]
            if st_name not in station_map:
                continue
            s_idx = station_map[st_name]
            df = pd.read_csv(
                fpath,
                usecols=lambda x: x in ("日期", "測項") or x.isdigit(),
                na_values=na_vals,
                encoding="utf-8-sig",
                engine="c",
            )
            df = df[df["測項"].isin(self.feature_map)]
            if df.empty:
                continue

            df_melt = df.melt(id_vars=["日期", "測項"], var_name="Hour", value_name="Value")
            df_melt["TimeStr"] = (
                df_melt["日期"].str.replace(r"[-/]", "", regex=True)
                + df_melt["Hour"].astype(int).astype(str).str.zfill(2)
            )
            df_melt = df_melt[df_melt["TimeStr"].isin(time_index_map)]
            if df_melt.empty:
                continue

            t_idx = df_melt["TimeStr"].map(time_index_map).values
            f_idx = df_melt["測項"].map(self.feature_map).values
            vals = pd.to_numeric(df_melt["Value"], errors="coerce").values
            ok = ~np.isnan(vals) & (vals >= 0)
            tensor[t_idx[ok], s_idx, f_idx[ok]] = vals[ok]

        os.makedirs(os.path.dirname(self.cfg.output_h5) or ".", exist_ok=True)
        with h5py.File(self.cfg.output_h5, "w") as f:
            f.create_dataset(
                "data", data=tensor, dtype="float32",
                chunks=(1, num_stations, len(self.cfg.features)), compression="lzf",
            )
            f.create_dataset("geo", data=station_coords, dtype="float32")
            f.create_dataset("timestamps", data=timestamps.strftime("%Y%m%d%H00").values.astype("S"))
            f.create_dataset("columns", data=np.array(self.cfg.features, dtype="S"))
        print(f"Saved: {self.cfg.output_h5} {tensor.shape}")
        return self.cfg.output_h5

if __name__ == "__main__":
    SparseTargetBuilder(CONFIG).build()
