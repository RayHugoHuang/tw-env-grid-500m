"""Shared Cartopy map/video rendering utilities and monthly Airbox PM2.5 video generator."""
from dataclasses import dataclass
from pathlib import Path

import imageio, matplotlib
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import pandas as pd
from tqdm import tqdm
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
TAIWAN_EXTENT = [119.98, 122.02, 21.86, 25.31]

@dataclass(frozen=True)
class VisConfig:
    """Configuration for monthly Airbox PM2.5 MP4 rendering."""
    years: tuple = (2021, 2022, 2023, 2024, 2025)  # Target years to render
    data_dir: Path = BASE_DIR / "output/iot_data"  # Input monthly CSV root directory
    output_dir: Path = BASE_DIR / "output/videos"  # Output MP4 directory
    fps: int = 8                                   # Frames per second
    vmin: float = 0.0                              # Colorbar minimum (ug/m3)
    vmax: float = 80.0                             # Colorbar maximum (ug/m3)

CONFIG = VisConfig()

def setup_map_ax(ax, extent: list = TAIWAN_EXTENT, left_labels: bool = True) -> None:
    """Configure a Cartopy PlateCarree axis with coastline and formatted gridlines."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = left_labels

def calc_tight_bbox(fig, pad: int = 3) -> tuple:
    """Compute even-sized pixel crop bounds (ymin, ymax, xmin, xmax) for H.264 encoding."""
    bbox = fig.get_tightbbox(fig.canvas.get_renderer())
    h, w, _ = np.asarray(fig.canvas.buffer_rgba()).shape
    ymin = max(0, int(h - bbox.y1 * fig.dpi) - pad)
    ymax = min(h, int(h - bbox.y0 * fig.dpi) + pad)
    xmin = max(0, int(bbox.x0 * fig.dpi) - pad)
    xmax = min(w, int(bbox.x1 * fig.dpi) + pad)
    if (ymax - ymin) % 2 != 0:
        ymax -= 1
    if (xmax - xmin) % 2 != 0:
        xmax -= 1
    return ymin, ymax, xmin, xmax

def render_video_frames(fig, items: list, update_fn, output_mp4: Path, fps: int = 6, pad: int = 3) -> None:
    """Render an H.264 MP4 by calling update_fn(item) per frame with tight margin cropping."""
    fig.canvas.draw()
    ymin, ymax, xmin, xmax = calc_tight_bbox(fig, pad=pad)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(output_mp4), fps=fps, format="FFMPEG", codec="libx264", macro_block_size=None) as writer:
        for item in tqdm(items, desc=f"Rendering {output_mp4.name}", leave=False):
            update_fn(item)
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[ymin:ymax, xmin:xmax, :3])
    plt.close(fig)
    tqdm.write(f"Saved: {output_mp4.name} ({len(items)} frames)")

def render_month_video(csv_path: Path, output_mp4: Path, fps: int = 8, vmin: float = 0.0, vmax: float = 80.0) -> None:
    """Render a monthly Airbox PM2.5 MP4 video from an hourly CSV file."""
    if not csv_path.exists():
        tqdm.write(f"Warning: CSV file not found ({csv_path})")
        return
    time_groups = list(pd.read_csv(csv_path, parse_dates=["time"]).groupby("time"))
    if not time_groups:
        tqdm.write(f"Warning: No data in {csv_path}")
        return

    fig, ax = plt.subplots(figsize=(6, 8), dpi=100, subplot_kw={"projection": ccrs.PlateCarree()})
    setup_map_ax(ax, TAIWAN_EXTENT)
    init_time, init_df = time_groups[0]
    sc = ax.scatter(
        init_df["lon"], init_df["lat"], c=init_df["PM2.5"], cmap="turbo",
        s=2, alpha=0.8, vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(),
    )
    cbar = plt.colorbar(sc, ax=ax, orientation="vertical", pad=0.01, shrink=0.8, aspect=45)
    cbar.set_label("PM2.5 (μg/m³)", fontsize=11)
    title_text = ax.set_title(f"Taiwan Airbox PM2.5\n{init_time:%Y-%m-%d %H:00}", fontsize=13)
    fig.tight_layout()

    def update(item):
        """Update scatter artist and title for one hourly frame."""
        t_val, sub_df = item
        sc.set_offsets(sub_df[["lon", "lat"]].values)
        sc.set_array(sub_df["PM2.5"].values)
        title_text.set_text(f"Taiwan Airbox PM2.5\n{t_val:%Y-%m-%d %H:00}")

    render_video_frames(fig, time_groups, update, output_mp4, fps=fps, pad=3)

def main(cfg: VisConfig = CONFIG) -> None:
    """Generate monthly MP4 videos for all configured years."""
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    for y in cfg.years:
        for m in range(1, 13):
            ym = f"{y}{m:02d}"
            csv_file = cfg.data_dir / str(y) / f"pm25_hourly_{ym}.csv"
            render_month_video(csv_file, cfg.output_dir / f"pm25_video_{ym}.mp4", cfg.fps, cfg.vmin, cfg.vmax)

if __name__ == "__main__":
    main()
