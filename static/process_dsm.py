"""Bin MOI 100 m DSM .grd tiles onto the shared 0.005 deg (~500 m) WGS84 grid."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from grid_config import DSM_DIR, H, LAT_MAX, LAT_MIN, LON_MAX, LON_MIN, W, tm2_to_wgs84, to_index, write_h5

@dataclass(frozen=True)
class DsmConfig:
    """Configuration for MOI 100 m DSM gridding."""
    dsm_dir: Path = DSM_DIR            # Root directory containing *100MDSM/*.grd tiles
    output_name: str = "dsm_500m.h5"   # Output HDF5 filename under output/
    fill_value: float = 0.0            # Elevation fill value for cells without data

CONFIG = DsmConfig()

def main(cfg: DsmConfig = CONFIG) -> Path:
    """Stream-bin and average MOI 100 m DSM .grd tiles onto the shared 800x400 grid."""
    files = sorted(cfg.dsm_dir.rglob("*100MDSM/*.grd"))
    assert files, f"No .grd files found in {cfg.dsm_dir}"
    print(f"Streaming and binning {len(files)} DSM .grd files...")

    elev_sum = np.zeros((H, W), dtype=np.float64)  # (H, W)
    elev_cnt = np.zeros((H, W), dtype=np.int32)    # (H, W)
    for f in files:
        raw = pd.read_csv(f, sep=r"\s+", header=None, dtype=np.float32).to_numpy()
        if raw.size == 0:
            continue
        lon, lat = tm2_to_wgs84(raw[:, 0], raw[:, 1])
        r, c, m = to_index(lon, lat)
        np.add.at(elev_sum, (r, c), raw[m, 2])  # Column 2 = elevation (m)
        np.add.at(elev_cnt, (r, c), 1)

    valid = elev_cnt > 0
    elevation = np.divide(
        elev_sum, elev_cnt, out=np.full((H, W), cfg.fill_value, dtype=np.float64), where=valid
    ).astype(np.float32)

    h5_path = write_h5(
        cfg.output_name,
        {"elevation": elevation},
        {
            "description": "Taiwan DSM binned to 500m resolution (WGS84)",
            "min_lon": LON_MIN,
            "max_lon": LON_MAX,
            "min_lat": LAT_MIN,
            "max_lat": LAT_MAX,
            "fill_value": cfg.fill_value,
        },
    )
    print(f"Saved {h5_path}")
    return h5_path

if __name__ == "__main__":
    main()
