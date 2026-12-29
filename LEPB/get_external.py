"""Aggregate standardized LEPB station CSVs into a compressed (T, N, C) HDF5 tensor."""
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
    site_csv: Path = BASE_DIR / "local_sitecoor.csv"        # Station coordinate metadata CSV
    root_dir: Path = BASE_DIR / "output/external"           # Root directory containing standardized station CSVs
    output_h5: Path = BASE_DIR / "output/external_2025.h5"  # Output HDF5 file path
    start_date: str = "2025010100"                          # Start hour (YYYYMMDDHH, UTC+8)
    end_date: str = "2025123123"                            # End hour (YYYYMMDDHH, UTC+8)
    lat_range: tuple = (21.5, 25.5)                         # Valid latitude bounds (deg)
    lon_range: tuple = (120.0, 122.0)                       # Valid longitude bounds (deg)
    features: tuple = FEATURES                              # Target pollutant channel order
    na_values: tuple = NA_VALUES                            # Missing-value sentinel tokens

CONFIG = BuildExternalConfig()

def run(cfg: BuildExternalConfig = CONFIG) -> Path:
    """Read standardized station CSVs, pack into LZF-compressed (T, N, C) HDF5 tensor, and return path."""
    lat_min, lat_max = cfg.lat_range
    lon_min, lon_max = cfg.lon_range
    feature_map = {f: i for i, f in enumerate(cfg.features)}

    df_site = pd.read_csv(cfg.site_csv, encoding="utf-8-sig")
    lons = df_site["longitude"].astype(float).to_numpy()
    lats = df_site["latitude"].astype(float).to_numpy()
    names = df_site["sitename"].astype(str).to_numpy()

    valid = (lons >= lon_min) & (lons <= lon_max) & (lats >= lat_min) & (lats <= lat_max)
    station_coords = np.column_stack((lons[valid], lats[valid])).astype(np.float32)  # (N, 2)
    station_map = {name: i for i, name in enumerate(names[valid])}
    num_stations = len(station_coords)
    assert num_stations > 0, f"No valid stations within bounds in {cfg.site_csv}"
    print(f"Valid stations: {num_stations}")

    timestamps = pd.date_range(
        pd.to_datetime(cfg.start_date, format="%Y%m%d%H"),
        pd.to_datetime(cfg.end_date, format="%Y%m%d%H"),
        freq="h",
    )
    time_index_map = {t: i for i, t in enumerate(timestamps.strftime("%Y%m%d%H"))}
    tensor = np.full((len(timestamps), num_stations, len(cfg.features)), np.nan, dtype=np.float32)  # (T, N, C)

    csv_files = sorted(cfg.root_dir.rglob("*.csv"))
    assert csv_files, f"No CSV files found under {cfg.root_dir}"
    na_vals = list(cfg.na_values)

    for fpath in csv_files:
        if (s_idx := station_map.get(fpath.stem)) is None:
            continue
        df = pd.read_csv(
            fpath,
            usecols=lambda x: x in ("日期", "測項") or x.isdigit(),
            na_values=na_vals,
            encoding="utf-8-sig",
            engine="c",
        )
        df = df[df["測項"].isin(feature_map)]
        if df.empty:
            continue

        df_melt = df.melt(id_vars=["日期", "測項"], var_name="Hour", value_name="Value")  # Wide 24h -> long rows
        df_melt["TimeStr"] = (
            df_melt["日期"].str.replace(r"[-/]", "", regex=True)
            + df_melt["Hour"].astype(int).astype(str).str.zfill(2)
        )
        df_melt = df_melt[df_melt["TimeStr"].isin(time_index_map)]
        if df_melt.empty:
            continue

        t_idx = df_melt["TimeStr"].map(time_index_map).to_numpy()
        f_idx = df_melt["測項"].map(feature_map).to_numpy()
        vals = pd.to_numeric(df_melt["Value"], errors="coerce").to_numpy()
        ok = ~np.isnan(vals) & (vals >= 0)  # Drop missing and negative sensor artifacts
        tensor[t_idx[ok], s_idx, f_idx[ok]] = vals[ok]

    cfg.output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(cfg.output_h5, "w") as f:
        f.create_dataset(
            "data", data=tensor, dtype="float32",
            chunks=(1, num_stations, len(cfg.features)), compression="lzf",
        )
        f.create_dataset("geo", data=station_coords, dtype="float32")
        f.create_dataset("timestamps", data=timestamps.strftime("%Y%m%d%H00").to_numpy().astype("S"))  # YYYYMMDDHH00
        f.create_dataset("columns", data=np.array(cfg.features, dtype="S"))
    print(f"Saved: {cfg.output_h5} {tensor.shape}")
    return cfg.output_h5

if __name__ == "__main__":
    run()
