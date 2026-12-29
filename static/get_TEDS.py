"""Aggregate TEDS emission inventory (.dbf) onto the shared 0.005 deg WGS84 grid."""
import re
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np

from grid_config import H, TEDS_DIR, W, tm2_to_wgs84, to_index, write_h5, zscore

@dataclass(frozen=True)
class TedsConfig:
    """Configuration for TEDS emission inventory gridding."""
    version: str = "13"                                                             # TEDS inventory version
    teds_dir: Path = TEDS_DIR                                                       # Input .dbf directory
    pollutants: tuple = ("TSP", "PM", "PM25", "SOX", "NOX", "THC", "NMHC", "CO")    # Target pollutant channels

CONFIG = TedsConfig()

def main(cfg: TedsConfig = CONFIG) -> None:
    """Build output/TEDS<version>.h5 with Z-scored emission channels and validity masks."""
    files = sorted(cfg.teds_dir.glob("*.dbf"))
    assert files, f"No .dbf files found in {cfg.teds_dir}"
    print(f"TEDS{cfg.version} files: {[f.name for f in files]}")

    patterns = [
        (i, re.compile(rf"(?:^|[^a-zA-Z0-9]){p}(?:[^a-zA-Z0-9]|$)", re.IGNORECASE))  # Match standalone token
        for i, p in enumerate(cfg.pollutants)
    ]
    grid = np.zeros((H, W, len(cfg.pollutants)), dtype=np.float32)  # (H, W, C)
    for f in files:
        print(f"Processing {f.name}...")
        df = gpd.read_file(f)
        if df.empty:
            continue
        if "WGS84_E" in df:
            lon, lat = df["WGS84_E"].to_numpy(), df["WGS84_N"].to_numpy()
        else:
            lon, lat = tm2_to_wgs84(df["UTME"].to_numpy(), df["UTMN"].to_numpy())  # Fallback: TWD97 TM2 -> WGS84
        r, c, m = to_index(lon, lat)
        for ch_idx, pat in patterns:
            if col := next((col_name for col_name in df.columns if pat.search(col_name)), None):
                np.add.at(grid[..., ch_idx], (r, c), df[col].to_numpy()[m])

    mask = grid > 0
    stats = [zscore(grid[..., i], mask[..., i]) for i in range(len(cfg.pollutants))]
    mean, std = [m for m, _ in stats], [s for _, s in stats]
    print(f"mean: {mean}\nstd: {std}")

    path = write_h5(
        f"TEDS{cfg.version}.h5",
        {"TEDS": grid, "TEDS_mask": mask},
        {"pollutants": ",".join(cfg.pollutants), "mean": mean, "std": std},
    )
    print(f"Saved {path}")

if __name__ == "__main__":
    main()
