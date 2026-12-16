"""Visualize a single timestep of the (T, C, H, W) CODiS HDF5 grid with Taiwan coastline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import h5py, matplotlib
import cartopy.crs as ccrs
import numpy as np
import pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent

@dataclass
class VisConfig:
    """User-editable settings for HDF5 grid visualization."""
    h5_path: Path = BASE_DIR / "output/cwa_grid_2021_2025.h5"  # Input HDF5 grid file
    station_meta: Optional[Path] = BASE_DIR / "output/parquet/station_meta.parquet"  # Optional station coords overlay
    timestamp: Optional[str] = "2024-07-24 12:00"  # Target timestamp (e.g. "2024-07-24 12:00"); None = first written hour
    output_png: Path = BASE_DIR / "output/grid_preview.png"  # Output PNG image path
    dpi: int = 150  # Output image resolution
    quiver_step: int = 28  # Grid stride for wind vector arrows
    show_stations: bool = False  # True to overlay station locations as dots

CONFIG = VisConfig()
PANELS: Tuple[Tuple[int, int, str, str, str, bool], ...] = (
    (0, 0, "Tx", "Air Temperature (°C)", "RdYlBu_r", False),
    (0, 1, "RH", "Relative Humidity (%)", "YlGnBu", False),
    (0, 2, "StnPres", "Station Pressure (hPa)", "viridis", False),
    (0, 3, "Precp", "Precipitation (mm)", "Blues", False),
    (1, 0, "U", "Wind U (m/s, +East)", "coolwarm", True),
    (1, 1, "V", "Wind V (m/s, +North)", "coolwarm", True),
    (1, 3, "GloblRad", "Global Solar Radiation (MJ/m²)", "inferno", False),
)

def resolve_time_index(hf: h5py.File, target_ts: Optional[str]) -> Tuple[int, str]:
    """Find the requested timestamp index, or default to the first written timestep."""
    ts_list = [t.decode("ascii") for t in hf["timestamps"][:]]
    written = hf["written"][:]
    if target_ts is not None:
        norm = pd.Timestamp(target_ts).strftime("%Y-%m-%dT%H:%M:%S")
        assert norm in ts_list, f"Timestamp {norm} not found in HDF5"
        idx = ts_list.index(norm)
        assert written[idx], f"Timestamp {norm} has not been written yet in HDF5"
        return idx, norm

    written_idx = np.flatnonzero(written)
    assert len(written_idx) > 0, "No written timesteps found in HDF5"
    idx = int(written_idx[0])
    return idx, ts_list[idx]

def load_overlay_stations(meta_path: Optional[Path], extent: Tuple[float, float, float, float]) -> Optional[pd.DataFrame]:
    """Load station coordinates within the plotted geographic extent if available."""
    if meta_path is None or not meta_path.exists():
        return None
    df = pd.read_parquet(meta_path, columns=["lon", "lat"]).dropna()
    lon_min, lon_max, lat_min, lat_max = extent
    mask = (df["lon"] >= lon_min) & (df["lon"] <= lon_max) & (df["lat"] >= lat_min) & (df["lat"] <= lat_max)
    return df.loc[mask]

def plot_panel(ax: plt.Axes, arr: np.ndarray, title: str, cmap: str, extent: Tuple[float, float, float, float],
                proj: ccrs.CRS, symmetric: bool, stations: Optional[pd.DataFrame], origin: str = "lower",
                show_xlabel: bool = False, show_ylabel: bool = False) -> None:
    """Render one 2D grid channel with Taiwan 10m coastline and colorbar."""
    lon_min, lon_max, lat_min, lat_max = extent
    ax.set_extent(extent, crs=proj)
    ax.set_facecolor("#f0f2f5")
    kwargs = {"origin": origin, "extent": extent, "transform": proj, "cmap": cmap}
    if symmetric and np.isfinite(arr).any():
        vmax = float(np.nanmax(np.abs(arr)))
        if vmax > 0.0:
            kwargs["vmin"], kwargs["vmax"] = -vmax, vmax

    im = ax.imshow(arr, **kwargs)
    ax.coastlines(resolution="10m", color="black", linewidth=0.8)
    if stations is not None and not stations.empty:
        ax.scatter(stations["lon"], stations["lat"], s=3, c="black", alpha=0.45, linewidths=0, transform=proj)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(np.linspace(lon_min, lon_max, 5), crs=proj)
    ax.set_yticks(np.linspace(lat_min, lat_max, 5), crs=proj)
    if show_xlabel:
        ax.set_xlabel("Lon (°E)", fontsize=14)
    if show_ylabel:
        ax.set_ylabel("Lat (°N)", fontsize=14)
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.06, aspect=40, pad=0.01)

def run(cfg: VisConfig = CONFIG) -> Path:
    """Load one timestep from HDF5 and save an 8-panel geographic preview PNG."""
    with h5py.File(cfg.h5_path, "r") as hf:
        t_idx, ts_label = resolve_time_index(hf, cfg.timestamp)
        channels = [c.decode("ascii") for c in hf["channels"][:]]
        lats = hf["lat"][:].astype(np.float32)
        lons = hf["lon"][:].astype(np.float32)
        frame = hf["data"][t_idx].astype(np.float32)

    ch_map = {ch: frame[i] for i, ch in enumerate(channels)}
    origin = "lower" if lats[0] < lats[-1] else "upper"
    extent = (float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max()))
    proj = ccrs.PlateCarree()
    stations = load_overlay_stations(cfg.station_meta, extent) if cfg.show_stations else None

    fig, axes = plt.subplots(2, 4, figsize=(14, 11), subplot_kw={"projection": proj})
    fig.suptitle(f"CWA CODiS Grid Preview | {ts_label} (UTC+8) | {frame.shape[1]}x{frame.shape[2]}", fontsize=17)

    for r_i, c_i, ch, title, cmap, sym in PANELS:
        plot_panel(
            axes[r_i, c_i], ch_map[ch], title, cmap, extent, proj, sym, stations,
            origin=origin, show_xlabel=(r_i == 1), show_ylabel=(c_i == 0),
        )

    # Panel (1, 2): Wind speed magnitude + subsampled (U, V) quiver arrows.
    ax_w = axes[1, 2]
    u_arr, v_arr = ch_map["U"], ch_map["V"]
    plot_panel(
        ax_w, np.hypot(u_arr, v_arr), "Wind Speed (m/s) + Vectors", "plasma", extent, proj, False, None,
        origin=origin, show_xlabel=True, show_ylabel=False,
    )
    step = max(1, cfg.quiver_step)
    lon_g, lat_g = np.meshgrid(lons[::step], lats[::step])
    ax_w.quiver(
        lon_g, lat_g, u_arr[::step, ::step], v_arr[::step, ::step],
        color="white", alpha=0.85, scale=80, transform=proj,
    )

    cfg.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(wspace=0.05, hspace=0.15, top=0.93, bottom=0.05, left=0.02, right=0.98)
    fig.savefig(cfg.output_png, dpi=cfg.dpi)
    plt.close(fig)
    print(f"Saved preview image to {cfg.output_png}")
    return cfg.output_png

if __name__ == "__main__":
    run()
