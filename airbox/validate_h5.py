"""Inspect Airbox HDF5 attributes, plot station distribution, and render CSV-vs-HDF5 validation videos."""
from dataclasses import dataclass
from pathlib import Path

import h5py, matplotlib
import cartopy.crs as ccrs
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from process_pm25 import load_station_coords
from visualize_pm25 import TAIWAN_EXTENT, render_video_frames, setup_map_ax

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class ValidateConfig:
    """Configuration for Airbox HDF5 inspection and validation rendering."""
    years: tuple = (2021, 2022, 2023, 2024, 2025)                      # Target years for validation videos
    data_dir: Path = BASE_DIR / "output/iot_data"                      # Input monthly CSV root directory
    h5_path: Path = BASE_DIR / "output/pm25_grid_2021_2025.h5"         # Target 4D HDF5 grid path
    output_dir: Path = BASE_DIR / "output/h5_video"                    # Output validation MP4 directory
    station_csv: Path = BASE_DIR / "MOENV_iot_station.csv"             # Station metadata CSV for distribution plot
    station_fig: Path = BASE_DIR / "assets/airbox_distribution.png"    # Output PNG for station spatial distribution
    num_ts: int = None                                                 # Max timesteps per month (None = all)
    fps: int = 7                                                       # Video frame rate
    vmin: float = 0.0                                                  # Colorbar minimum (ug/m3)
    vmax: float = 80.0                                                 # Colorbar maximum (ug/m3)

CONFIG = ValidateConfig()

def inspect_h5(h5_path: Path = CONFIG.h5_path) -> dict:
    """Print and return HDF5 dataset shapes, attributes, and QC thresholds."""
    with h5py.File(h5_path, "r") as f:
        print(f"HDF5 Inspection: {h5_path}")
        for name, ds in f.items():
            print(f"  dataset[{name}]: shape={ds.shape}, dtype={ds.dtype}")
        attrs = dict(f.attrs.items())
        for k, v in attrs.items():
            print(f"  attr[{k}]: {v}")
        return attrs

def plot_station_distribution(station_csv: Path = CONFIG.station_csv, output_png: Path = CONFIG.station_fig) -> Path:
    """Plot geographic distribution of all Airbox micro-sensor stations."""
    df = load_station_coords(station_csv)
    fig, ax = plt.subplots(figsize=(6, 8), subplot_kw={"projection": ccrs.PlateCarree()})
    setup_map_ax(ax, TAIWAN_EXTENT)
    ax.scatter(df["lon"], df["lat"], s=1, c="blue", alpha=0.5, transform=ccrs.PlateCarree())
    ax.set_title(f"Airbox Station Distribution (N={len(df):,})")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved: {output_png}")
    return output_png

def render_validation_video(
    csv_path: Path, h5_path: Path, output_mp4: Path, num_ts: int = None, fps: int = 7, vmin: float = 0.0, vmax: float = 80.0
) -> None:
    """Render side-by-side comparison MP4 between raw CSV stations and HDF5 500 m grid."""
    if not csv_path.exists() or not h5_path.exists():
        return

    ym = csv_path.stem.split("_")[-1]
    df = pd.read_csv(csv_path, parse_dates=["time"])
    df = df[df["time"].dt.strftime("%Y%m") == ym]
    time_groups = list(df.groupby("time"))[:num_ts]
    if not time_groups:
        return

    with h5py.File(h5_path, "r") as h5_file:
        h5_data = h5_file["pm25"]
        ts = pd.to_datetime(h5_file["timestamps"][:].astype(str))
        time_index_map = {t: i for i, t in enumerate(ts)}
        time_groups = [(t, g) for t, g in time_groups if t in time_index_map]
        if not time_groups:
            return

        res = float(h5_file.attrs["resolution"])
        if "lat" in h5_file and "lon" in h5_file:
            lats, lons = h5_file["lat"][:], h5_file["lon"][:]
            img_extent = [
                float(lons[0]) - res / 2, float(lons[-1]) + res / 2,
                float(lats[0]) - res / 2, float(lats[-1]) + res / 2,
            ]
        else:
            lat_min, lat_max = h5_file.attrs["lat_range"]
            lon_min, lon_max = h5_file.attrs["lon_range"]
            img_extent = [lon_min, lon_max, lat_min, lat_max]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 7), dpi=100, subplot_kw={"projection": ccrs.PlateCarree()})
        setup_map_ax(ax1, TAIWAN_EXTENT, left_labels=True)
        setup_map_ax(ax2, TAIWAN_EXTENT, left_labels=False)

        init_time, init_df = time_groups[0]
        sc1 = ax1.scatter(
            init_df["lon"], init_df["lat"], c=init_df["PM2.5"], cmap="turbo",
            s=0.5, alpha=0.8, vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(),
        )
        title1 = ax1.set_title(f"Raw CSV Stations (N={len(init_df):,})", fontsize=11)

        init_grid = h5_data[time_index_map[init_time], 0]
        im2 = ax2.imshow(
            init_grid, origin="lower", extent=img_extent,
            cmap="turbo", vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), interpolation="nearest",
        )
        title2 = ax2.set_title(f"HDF5 500m Grid (Valid Cells={np.count_nonzero(~np.isnan(init_grid)):,})", fontsize=11)

        fig.subplots_adjust(wspace=0.15, top=0.93)
        cbar = fig.colorbar(im2, ax=[ax1, ax2], orientation="vertical", fraction=0.015, pad=0.01, aspect=50)
        cbar.set_label("PM2.5 (μg/m³)", fontsize=10)
        sup_title = fig.suptitle(f"Comparison: {init_time:%Y-%m-%d %H:00}", fontsize=13)

        def update(item):
            """Update scatter and grid artists for one validation timestamp."""
            t_val, sub_df = item
            sc1.set_offsets(sub_df[["lon", "lat"]].values)
            sc1.set_array(sub_df["PM2.5"].values)
            title1.set_text(f"Raw CSV Stations (N={len(sub_df):,})")
            grid_frame = h5_data[time_index_map[t_val], 0]
            im2.set_data(grid_frame)
            title2.set_text(f"HDF5 500m Grid (Valid Cells={np.count_nonzero(~np.isnan(grid_frame)):,})")
            sup_title.set_text(f"Comparison: {t_val:%Y-%m-%d %H:00}")

        render_video_frames(fig, time_groups, update, output_mp4, fps=fps, pad=5)

def main(cfg: ValidateConfig = CONFIG) -> None:
    """Inspect HDF5 metadata and render monthly validation comparison videos."""
    if cfg.h5_path.exists():
        inspect_h5(cfg.h5_path)
    for y in cfg.years:
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            render_validation_video(
                csv_path=cfg.data_dir / str(y) / f"pm25_hourly_{ym}.csv",
                h5_path=cfg.h5_path,
                output_mp4=cfg.output_dir / f"comparison_{ym}.mp4",
                num_ts=cfg.num_ts,
                fps=cfg.fps,
                vmin=cfg.vmin,
                vmax=cfg.vmax,
            )

if __name__ == "__main__":
    main()
