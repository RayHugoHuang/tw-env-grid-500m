"""Aggregate SEGIS land use (9 categories) and population density onto the shared grid."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from grid_config import COORDS_PATH, H, LAND_DIR, POP_DIR, W, to_index, write_h5, zscore

@dataclass(frozen=True)
class LandusePopConfig:
    """Configuration for SEGIS land use and population density gridding."""
    coords_path: Path = COORDS_PATH                                    # Centroid lookup CSV
    land_dir: Path = LAND_DIR                                          # County land use CSV directory
    pop_dir: Path = POP_DIR                                            # County population density CSV directory
    output_name: str = "landuse_pop.h5"                                # Output HDF5 filename under output/
    land_cols: tuple = tuple(f"L{k:02d}_SUM" for k in range(1, 10))    # 9 land use category columns

CONFIG = LandusePopConfig()

def load_county_csvs(folder_path: Path, cols: list) -> pd.DataFrame:
    """Concatenate county CSVs (skipping Chinese sub-header row 2); missing columns -> 0."""
    files = sorted(folder_path.glob("*.csv"))
    assert files, f"No CSV files found in {folder_path}"
    df = pd.concat(
        [pd.read_csv(f, skiprows=[1], encoding="utf-8-sig").reindex(columns=cols, fill_value=0.0) for f in files],
        ignore_index=True,
    )
    print(f"  {folder_path.name}: {len(df)} records from {len(files)} files")
    return df

def main(cfg: LandusePopConfig = CONFIG) -> None:
    """Build output/landuse_pop.h5 with area-weighted land use ratios and Z-scored population density."""
    land_cols = list(cfg.land_cols)
    print("Step 1: Loading and merging data on CODEBASE...")
    df = pd.read_csv(cfg.coords_path, usecols=["CODEBASE", "lon", "lat"], encoding="utf-8-sig")
    df = (
        df.merge(load_county_csvs(cfg.land_dir, ["CODEBASE", "AREA_SUM"] + land_cols), on="CODEBASE", how="left")
        .merge(load_county_csvs(cfg.pop_dir, ["CODEBASE", "P_DEN"]), on="CODEBASE", how="left")
        .fillna(0.0)
    )

    print("Step 2: Area-weighted grid aggregation...")
    r, c, m = to_index(df["lon"].to_numpy(), df["lat"].to_numpy())
    df = df[m]
    print(f"  {m.sum()} / {len(m)} codebases within grid")

    area = np.zeros((H, W), dtype=np.float64)                    # (H, W)
    pop = np.zeros((H, W), dtype=np.float64)                     # (H, W)
    land = np.zeros((H, W, len(land_cols)), dtype=np.float64)    # (H, W, C)
    np.add.at(area, (r, c), df["AREA_SUM"].to_numpy())
    np.add.at(land, (r, c), df[land_cols].to_numpy())
    np.add.at(pop, (r, c), (df["P_DEN"] * df["AREA_SUM"]).to_numpy())  # Total headcount = density * area

    valid = area > 0
    land_use = np.divide(land, area[..., None], out=np.zeros_like(land), where=valid[..., None]).astype(np.float32)  # Ratio
    land_use_mask = land_use > 0
    land_use[~land_use_mask] = np.nan

    pop_density = np.divide(pop, area, out=np.zeros_like(pop), where=valid).astype(np.float32)  # Area-weighted density
    pop_mask = pop_density > 0
    mean, std = zscore(pop_density, pop_mask)

    print("Step 3: Writing HDF5...")
    path = write_h5(
        cfg.output_name,
        {"land_use": land_use, "land_use_mask": land_use_mask, "pop_density": pop_density, "pop_mask": pop_mask},
        {"pop_mean": mean, "pop_std": std},
    )
    print(f"  Saved {path} (pop mean={mean:.2f}, std={std:.2f})")

if __name__ == "__main__":
    main()
