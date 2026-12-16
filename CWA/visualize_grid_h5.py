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
import matplotlib.ticker as mticker

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class VisConfig:
    """User-editable settings for HDF5 grid visualization."""
    h5_path: Path = BASE_DIR / "output/cwa_grid_2021_2025.h5"                        # Input HDF5 grid file
    station_meta: Optional[Path] = BASE_DIR / "output/parquet/station_meta.parquet"  # Optional station coords overlay
    timestamp: Optional[str] = "2024-07-24 12:00"                                    # Target timestamp; None = first hour
    output_png: Path = BASE_DIR / "output/grid_preview.png"                          # Output PNG image path
    dpi: int = 150                                                                   # Output image resolution
    quiver_step: int = 28                                                            # Grid stride for wind vector arrows
    show_stations: bool = False                                                      # True to overlay station dots

CONFIG = VisConfig()
PANEL_SPECS: Tuple[Tuple[str, str, str, bool], ...] = (
    ("Tx", "Air Temperature (°C)", "RdYlBu_r", False),
    ("RH", "Relative Humidity (%)", "YlGnBu", False),
    ("StnPres", "Station Pressure (hPa)", "viridis", False),
    ("Precp", "Precipitation (mm)", "Blues", False),
    ("U", "Wind U (m/s, +East)", "coolwarm", True),
    ("V", "Wind V (m/s, +North)", "coolwarm", True),
    ("WIND", "Wind Speed (m/s) + Vectors", "plasma", False),
    ("GloblRad", "Global Solar Radiation (MJ/m²)", "inferno", False),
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
    ax.set_title(title, fontsize=13)
    ax.set_xticks(np.linspace(lon_min, lon_max, 5), crs=proj)
    ax.set_yticks(np.linspace(lat_min, lat_max, 5), crs=proj)
    fmt = mticker.FormatStrFormatter("%.1f")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    if show_xlabel:
        ax.set_xlabel("Lon (°E)", fontsize=14)
    if show_ylabel:
        ax.set_ylabel("Lat (°N)", fontsize=14)
    ax.tick_params(labelsize=7)
    plt.colorbar(im, ax=ax, fraction=0.06, aspect=40, pad=0.01)

def run(cfg: VisConfig = CONFIG) -> Path:
    """Load one timestep from HDF5 and save a geographic preview PNG for available channels."""
    with h5py.File(cfg.h5_path, "r") as hf:
        t_idx, ts_label = resolve_time_index(hf, cfg.timestamp)
        channels = [c.decode("ascii") for c in hf["channels"][:]]
        lats = hf["lat"][:].astype(np.float32)
        lons = hf["lon"][:].astype(np.float32)
        frame = hf["data"][t_idx].astype(np.float32)  # (C, H, W)

    ch_map = {ch: frame[i] for i, ch in enumerate(channels)}
    has_wind = "U" in ch_map and "V" in ch_map
    active = [p for p in PANEL_SPECS if (has_wind if p[0] == "WIND" else p[0] in ch_map)]
    assert active, f"No recognized channels found in HDF5: {channels}"

    n_panels = len(active)
    nrows = 1 if n_panels <= 4 else 2
    ncols = int(np.ceil(n_panels / nrows))
    origin = "lower" if lats[0] < lats[-1] else "upper"
    extent = (float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max()))
    proj = ccrs.PlateCarree()
    stations = load_overlay_stations(cfg.station_meta, extent) if cfg.show_stations else None

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 5.2 * nrows), squeeze=False, subplot_kw={"projection": proj})
    fig.suptitle(f"CWA CODiS Grid Preview | {ts_label} (UTC+8) | {frame.shape[1]}x{frame.shape[2]}", fontsize=18, fontweight="bold")

    step = max(1, cfg.quiver_step)
    lon_g, lat_g = np.meshgrid(lons[::step], lats[::step])
    for k in range(nrows * ncols):
        r_i, c_i = divmod(k, ncols)
        ax = axes[r_i, c_i]
        if k >= n_panels:
            ax.axis("off")
            continue
        ch, title, cmap, sym = active[k]
        show_x = (r_i == nrows - 1) or (k + ncols >= n_panels)
        if ch == "WIND":
            u_arr, v_arr = ch_map["U"], ch_map["V"]
            plot_panel(
                ax, np.hypot(u_arr, v_arr), title, cmap, extent, proj, False, None,
                origin=origin, show_xlabel=show_x, show_ylabel=(c_i == 0),
            )
            ax.quiver(
                lon_g, lat_g, u_arr[::step, ::step], v_arr[::step, ::step],
                color="white", alpha=0.85, scale=80, transform=proj,
            )
        else:
            plot_panel(
                ax, ch_map[ch], title, cmap, extent, proj, sym, stations,
                origin=origin, show_xlabel=show_x, show_ylabel=(c_i == 0),
            )

    cfg.output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(wspace=0.05, hspace=0.12, top=0.92, bottom=0.04, left=0.02, right=0.98)
    fig.savefig(cfg.output_png, dpi=cfg.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved preview image to {cfg.output_png}")
    return cfg.output_png

if __name__ == "__main__":
    run()
