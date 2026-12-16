"""Validate static HDF5 array shapes and generate compact, coastline-aligned grid visualizations."""
import os
from dataclasses import dataclass

import h5py, matplotlib
import cartopy.crs as ccrs
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from grid_config import EXTENT, H, H5_DIR, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, VIS_DIR, W

@dataclass(frozen=True)
class VerifyConfig:
    """Configuration for HDF5 verification and visualization."""
    h5_dir: str = H5_DIR    # Input HDF5 directory
    vis_dir: str = VIS_DIR  # Output PNG directory
    dpi: int = 200          # Saved figure resolution

CONFIG = VerifyConfig()

LAND_NAMES = [
    "L01: Agriculture", "L02: Forest", "L03: Transportation",
    "L04: Water Conservancy", "L05: Built-up", "L06: Public Facilities",
    "L07: Recreation", "L08: Salt & Mining", "L09: Others",
]

def plot_grid(
    stack, titles: list, suptitle: str, fname: str, nrows: int, ncols: int, figsize: tuple,
    vis_dir: str = VIS_DIR, dpi: int = 200, cbar_label: str = "", vmin=None, vmax=None,
    cmap: str = "viridis", coast_color: str = "#555555", coast_lw: float = 0.6,
    bg_color: str = "#f5f7fa",
) -> None:
    """Plot 2D or 3D channel stacks in a compact Cartopy grid with a shared colorbar."""
    if stack.ndim == 2:
        stack = stack[..., None]
    n = stack.shape[-1]
    proj = ccrs.PlateCarree()
    xticks = np.linspace(LON_MIN, LON_MAX, 3 if ncols > 1 else 5)
    yticks = np.linspace(LAT_MIN, LAT_MAX, 5)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize, squeeze=False,
        subplot_kw={"projection": proj}, layout="constrained",
    )
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.01, wspace=0.03, hspace=0.01)
    im = None
    for k in range(nrows * ncols):
        row, col = divmod(k, ncols)
        ax = axes[row, col]
        if k >= n:
            ax.axis("off")
            continue
        ax.set_extent(EXTENT, crs=proj)
        ax.set_facecolor(bg_color)
        im = ax.imshow(
            stack[..., k], origin="lower", extent=EXTENT, transform=proj,
            vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest",
        )
        ax.coastlines(resolution="10m", color=coast_color, linewidth=coast_lw)
        ax.set_title(titles[k], fontsize=10 if n > 1 else 13, pad=2)
        ax.set_xticks(xticks, crs=proj)
        ax.set_yticks(yticks, crs=proj)
        ax.tick_params(labelsize=7.5)
        if row == nrows - 1 or k + ncols >= n:
            ax.set_xlabel("Lon (°E)", fontsize=10)
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel("Lat (°N)", fontsize=10)
        else:
            ax.set_yticklabels([])

    if im is not None:
        cbar = fig.colorbar(
            im, ax=axes.ravel().tolist(), location="right",
            fraction=0.035 if ncols > 1 else 0.055, pad=0.01, aspect=36,
        )
        if cbar_label:
            cbar.set_label(cbar_label, fontsize=10)
        cbar.ax.tick_params(labelsize=8)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, weight="bold")

    path = os.path.join(vis_dir, fname)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  Saved {path}")

def vis_landuse_pop(f, cfg: VerifyConfig) -> None:
    """Visualize population density and 9-category land use ratios."""
    plot_grid(
        f["pop_density"][:], ["Population Density (Z-score)"], "", "pop_density_visualization.png",
        1, 1, (4.2, 7.2), cfg.vis_dir, cfg.dpi, cbar_label="Z-score",
        vmin=-0.5, vmax=4.0, cmap="viridis",
    )
    plot_grid(
        f["land_use"][:], LAND_NAMES, "Taiwan 9-Category Land Use Ratios", "land_use_visualization.png",
        3, 3, (6.0, 9.4), cfg.vis_dir, cfg.dpi, cbar_label="Area Ratio",
        vmin=0.0, vmax=1.0, cmap="plasma",
    )

def vis_teds(f, cfg: VerifyConfig) -> None:
    """Visualize 8-pollutant TEDS emission Z-scores."""
    pollutants = f.attrs["pollutants"].split(",")
    plot_grid(
        f["TEDS"][:], pollutants, "TEDS 13 Emissions (Z-score)", "TEDS13_visualization.png",
        2, 4, (8.0, 6.9), cfg.vis_dir, cfg.dpi, cbar_label="Z-score",
        vmin=-0.5, vmax=3.0, cmap="YlOrRd",
    )

def vis_dsm(f, cfg: VerifyConfig) -> None:
    """Visualize 500 m binned Digital Surface Model elevation with 10m coastline."""
    plot_grid(
        f["elevation"][:], ["Taiwan 500 m DSM Elevation"], "", "dsm_500m_visualization.png",
        1, 1, (4.2, 7.2), cfg.vis_dir, cfg.dpi, cbar_label="Elevation (m)",
        vmin=0.0, vmax=3800.0, cmap="terrain", coast_color="white", coast_lw=0.75, bg_color="#1f3b73",
    )

TARGETS = {"landuse_pop.h5": vis_landuse_pop, "TEDS13.h5": vis_teds, "dsm_500m.h5": vis_dsm}

def main(cfg: VerifyConfig = CONFIG) -> None:
    """Check shapes of all available static HDF5 files and render visualizations."""
    os.makedirs(cfg.vis_dir, exist_ok=True)

    for name, vis in TARGETS.items():
        path = os.path.join(cfg.h5_dir, name)
        if not os.path.exists(path):
            print(f"Skip {name}: not found")
            continue
        with h5py.File(path, "r") as f:
            for k, d in f.items():
                assert d.ndim < 2 or d.shape[:2] == (H, W), f"{name}/{k}: unexpected shape {d.shape}"
            print(f"{name}: shape check PASSED")
            vis(f, cfg)

if __name__ == "__main__":
    main()
