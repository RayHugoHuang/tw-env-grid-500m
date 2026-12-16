"""Plot yearly active CWA weather station locations (2021-2025) with Taiwan 10m coastline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib
import cartopy.crs as ccrs
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class StationMapConfig:
    """User-editable settings for yearly active station map visualization."""
    parquet_dir: Path = BASE_DIR / "output/parquet"              # Directory with yearly Parquet & station_meta.parquet
    output_png: Path = BASE_DIR / "output/stations_by_year.png"  # Output PNG image path
    years: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)      # Years to plot side-by-side
    lat_min: float = 21.5                                        # Southern boundary (degrees N)
    lat_max: float = 25.5                                        # Northern boundary (degrees N)
    lon_min: float = 120.0                                       # Western boundary (degrees E)
    lon_max: float = 122.0                                       # Eastern boundary (degrees E)
    dpi: int = 150                                               # Output image resolution

CONFIG = StationMapConfig()
TYPE_STYLES: Tuple[Tuple[str, str, str, int, float, int], ...] = (
    ("auto_C1", "Rain Gauge (auto_C1)", "#7f8c8d", 5, 0.55, 1),
    ("auto_C0", "Auto Weather (auto_C0)", "#1f77b4", 8, 0.75, 2),
    ("agr", "Agriculture (agr)", "#2ca02c", 11, 0.85, 3),
    ("autotypeA", "Auto Type A (autotypeA)", "#ff7f0e", 18, 0.95, 4),
    ("cwb", "CWA Manned (cwb)", "#d62728", 22, 0.95, 5),
)

def load_box_stations(cfg: StationMapConfig) -> pd.DataFrame:
    """Load station metadata within the configured lat/lon bounding box."""
    cols = ["station_id", "stn_type", "lon", "lat"]
    meta = pd.read_parquet(cfg.parquet_dir / "station_meta.parquet", columns=cols).dropna(subset=["lon", "lat"])
    meta["station_id"] = meta["station_id"].astype(str).str.strip()
    meta = meta.drop_duplicates(subset=["station_id"]).set_index("station_id")
    in_box = meta["lat"].between(cfg.lat_min, cfg.lat_max) & meta["lon"].between(cfg.lon_min, cfg.lon_max)
    return meta.loc[in_box]

def run(cfg: StationMapConfig = CONFIG) -> Path:
    """Plot yearly active station maps by station type and save as a PNG."""
    meta = load_box_stations(cfg)
    proj = ccrs.PlateCarree()
    extent = (cfg.lon_min, cfg.lon_max, cfg.lat_min, cfg.lat_max)
    n_yr = len(cfg.years)

    fig, axes = plt.subplots(1, n_yr, figsize=(3.3 * n_yr, 7.2), subplot_kw={"projection": proj})
    if n_yr == 1:
        axes = [axes]
    fig.suptitle(f"Active CWA Weather Stations by Year ({cfg.years[0]}–{cfg.years[-1]})", fontsize=18, fontweight="bold")

    xticks = np.linspace(cfg.lon_min, cfg.lon_max, 5)
    yticks = np.linspace(cfg.lat_min, cfg.lat_max, 5)

    for idx, yr in enumerate(cfg.years):
        ax = axes[idx]
        ax.set_extent(extent, crs=proj)
        ax.set_facecolor("#f0f2f5")
        ax.coastlines(resolution="10m", color="black", linewidth=0.8)

        pq_path = cfg.parquet_dir / f"codis_hourly_{yr}.parquet"
        sids = pd.read_parquet(pq_path, columns=["station_id"])["station_id"].unique()
        sub = meta.loc[meta.index.intersection(sids)]

        for stype, label, color, sz, alpha, z in TYPE_STYLES:
            pts = sub[sub["stn_type"] == stype]
            if not pts.empty:
                ax.scatter(
                    pts["lon"], pts["lat"], s=sz, c=color, alpha=alpha,
                    linewidths=0.2, edgecolors="white" if sz >= 18 else "none",
                    transform=proj, zorder=z, label=label if idx == 0 else None,
                )

        ax.set_title(f"{yr} (n = {len(sub)})", fontsize=15)
        ax.set_xticks(xticks, crs=proj)
        ax.set_yticks(yticks, crs=proj)
        ax.set_xlabel("Lon (°E)", fontsize=14)
        if idx == 0:
            ax.set_ylabel("Lat (°N)", fontsize=14)
        ax.tick_params(labelsize=7)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=len(TYPE_STYLES),
        frameon=True, fontsize=14, markerscale=1.6, bbox_to_anchor=(0.5, 0.00), borderaxespad=0.2, 
    )
    fig.subplots_adjust(left=0.03, right=0.99, top=0.90, bottom=0.12, wspace=0.05)

    cfg.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.output_png, dpi=cfg.dpi)
    plt.close(fig)
    print(f"Saved yearly station map to {cfg.output_png}")
    return cfg.output_png

if __name__ == "__main__":
    run()
