"""Aggregate TEDS emission inventory (.dbf) onto the shared 0.005 deg WGS84 grid."""
import glob, os, re
from dataclasses import dataclass

import geopandas as gpd
import numpy as np

from grid_config import H, TEDS_DIR, W, tm2_to_wgs84, to_index, write_h5, zscore

@dataclass(frozen=True)
class TedsConfig:
    """Configuration for TEDS emission inventory gridding."""
    version: str = "13"                                                                # TEDS inventory version
    teds_dir: str = TEDS_DIR                                                           # Input .dbf directory
    pollutants: tuple = ("TSP", "PM", "PM25", "SOX", "NOX", "THC", "NMHC", "CO")       # Target pollutant channels

CONFIG = TedsConfig()

def compile_patterns(pollutants: tuple) -> list:
    """Precompile standalone keyword regex patterns for each pollutant."""
    return [(i, re.compile(rf"(?:^|[^a-zA-Z0-9]){p}(?:[^a-zA-Z0-9]|$)", re.IGNORECASE)) for i, p in enumerate(pollutants)]

def aggregate_teds(files: list, pollutants: tuple) -> np.ndarray:
    """Sum emissions across all TEDS source files into an (H, W, C) float32 grid."""
    patterns = compile_patterns(pollutants)
    grid = np.zeros((H, W, len(pollutants)), dtype=np.float32)
    for f in files:
        print(f"Processing {os.path.basename(f)}...")
        df = gpd.read_file(f)
        if df.empty:
            continue
        if "WGS84_E" in df:
            lon, lat = df["WGS84_E"].values, df["WGS84_N"].values
        else:
            lon, lat = tm2_to_wgs84(df["UTME"].values, df["UTMN"].values)
        r, c, m = to_index(lon, lat)
        for ch_idx, pat in patterns:
            col = next((col_name for col_name in df.columns if pat.search(col_name)), None)
            if col:
                np.add.at(grid[..., ch_idx], (r, c), df[col].values[m])
    return grid

def main(cfg: TedsConfig = CONFIG) -> None:
    """Build output/TEDS<version>.h5 with Z-scored emission channels and validity masks."""
    files = sorted(glob.glob(os.path.join(cfg.teds_dir, "*.dbf")))
    assert files, f"No .dbf files found in {cfg.teds_dir}"
    print(f"TEDS{cfg.version} files: {[os.path.basename(f) for f in files]}")

    grid = aggregate_teds(files, cfg.pollutants)
    mask = grid > 0
    mean, std = map(list, zip(*(zscore(grid[..., i], mask[..., i]) for i in range(len(cfg.pollutants)))))
    print(f"mean: {mean}\nstd: {std}")

    path = write_h5(
        f"TEDS{cfg.version}.h5",
        {"TEDS": grid, "TEDS_mask": mask},
        {"pollutants": ",".join(cfg.pollutants), "mean": mean, "std": std},
    )
    print(f"Saved {path}")

if __name__ == "__main__":
    main()
