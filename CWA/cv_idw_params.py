"""Leave-One-Station-Out Cross-Validation (LOSO-CV) for k-NN Smoothed IDW hyperparameters."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from tqdm import tqdm

from build_grid_h5 import CHANNELS, compute_wind_uv, load_station_coords, to_km_xy

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class CVConfig:
    """User-editable settings for IDW Leave-One-Station-Out Cross-Validation."""
    parquet_dir: Path = BASE_DIR / "output/parquet"                   # Directory with yearly Parquet & station_meta.parquet
    output_csv: Path = BASE_DIR / "output/idw_loso_cv.csv"            # Output CSV table for paper / supplementary material
    years: Tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)           # Years to sample from
    samples_per_year: int = 4000                                      # Random hourly timestamps sampled per year
    k_values: Tuple[int, ...] = tuple(range(1, 21))                   # Candidate neighbor counts k (1..20)
    s_values: Tuple[float, ...] = tuple(float(x) for x in range(13))  # Candidate smoothing radii s in km (0..12)
    idw_power: float = 2.0                                            # Inverse-distance exponent p
    lat_min: float = 21.5                                             # Southern boundary for station filtering
    lat_max: float = 25.5                                             # Northern boundary for station filtering
    lon_min: float = 120.0                                            # Western boundary for station filtering
    lon_max: float = 122.0                                            # Eastern boundary for station filtering
    seed: int = 42                                                    # Random seed for reproducible sampling

CONFIG = CVConfig()

def evaluate_hour(
    pts: np.ndarray,
    vals: np.ndarray,
    k_values: Tuple[int, ...],
    s_values: Tuple[float, ...],
    power: float,
    stats: Dict[Tuple[int, float], List[float]],
) -> None:
    """Accumulate LOSO squared error and sample count for all (k, s) pairs."""
    n = len(vals)
    max_k = min(max(k_values), n - 1)
    if max_k < 1:
        return

    # Query max_k + 1 neighbors and drop column 0 (self) for exact leave-one-station-out.
    dists, idxs = KDTree(pts).query(pts, k=max_k + 1)
    dists = dists[:, 1:]
    nbr_vals = vals[idxs[:, 1:]]
    d_pow = np.power(dists, power)

    for s in s_values:
        w_all = 1.0 / (d_pow + np.power(s, power) + 1e-6)
        w_cum = np.cumsum(w_all, axis=1)
        wv_cum = np.cumsum(w_all * nbr_vals, axis=1)
        for k in k_values:
            col_i = min(k, max_k) - 1
            err = (wv_cum[:, col_i] / w_cum[:, col_i]) - vals
            acc = stats[(k, s)]
            acc[0] += float(np.dot(err, err))
            acc[1] += n

def run(cfg: CVConfig = CONFIG) -> pd.DataFrame:
    """Run LOSO-CV across sampled hourly snapshots and save RMSE summary CSV."""
    rng = np.random.default_rng(cfg.seed)
    cos_lat = float(np.cos(np.deg2rad(0.5 * (cfg.lat_min + cfg.lat_max))))
    coords = load_station_coords(cfg.parquet_dir)
    in_box = (
        coords["lat"].between(cfg.lat_min, cfg.lat_max)
        & coords["lon"].between(cfg.lon_min, cfg.lon_max)
    )
    coords = coords.loc[in_box]
    st_xy = {
        sid: xy
        for sid, xy in zip(coords.index, to_km_xy(coords["lat"].to_numpy(), coords["lon"].to_numpy(), cos_lat))
    }

    # Accumulators: channel -> (k, s) -> [sum_sq_err, count]
    accum: Dict[str, Dict[Tuple[int, float], List[float]]] = {
        ch: {(k, s): [0.0, 0.0] for k in cfg.k_values for s in cfg.s_values}
        for ch in CHANNELS
    }

    for yr in cfg.years:
        pq_path = cfg.parquet_dir / f"codis_hourly_{yr}.parquet"
        if not pq_path.exists():
            continue
        ts_all = pd.read_parquet(pq_path, columns=["timestamp"])["timestamp"].unique()
        n_pick = min(cfg.samples_per_year, len(ts_all))
        picked = np.sort(rng.choice(ts_all, size=n_pick, replace=False))

        df = pd.read_parquet(pq_path, filters=[("timestamp", "in", picked.tolist())])
        df = df[df["station_id"].isin(st_xy)]
        if "WS" in df.columns and "WD" in df.columns:
            df["U"], df["V"] = compute_wind_uv(df["WS"].to_numpy(np.float32), df["WD"].to_numpy(np.float32))

        for _, grp in tqdm(df.groupby("timestamp", sort=True), total=n_pick, desc=f"LOSO-CV {yr}", unit="hr"):
            sids = grp["station_id"].to_numpy()
            pts_all = np.array([st_xy[s] for s in sids], dtype=np.float64)
            for ch in CHANNELS:
                if ch not in grp.columns:
                    continue
                vals = grp[ch].to_numpy(dtype=np.float64)
                valid = ~np.isnan(vals)
                if valid.sum() > 1:
                    evaluate_hour(pts_all[valid], vals[valid], cfg.k_values, cfg.s_values, cfg.idw_power, accum[ch])

    rows = []
    for k in cfg.k_values:
        for s in cfg.s_values:
            row: Dict[str, object] = {"k": k, "s_km": s}
            for ch in CHANNELS:
                sse, cnt = accum[ch][(k, s)]
                row[f"{ch}_RMSE"] = np.sqrt(sse / cnt) if cnt > 0 else np.nan
            rows.append(row)

    res = pd.DataFrame(rows)
    # Compute mean relative RMSE across all channels (1.0 = best possible per channel).
    rel_cols = [res[f"{ch}_RMSE"] / res[f"{ch}_RMSE"].min() for ch in CHANNELS]
    res.insert(2, "mean_rel_RMSE", np.mean(rel_cols, axis=0))
    res = res.sort_values("mean_rel_RMSE").reset_index(drop=True)

    cfg.output_csv.parent.mkdir(parents=True, exist_ok=True)
    res.round(5).to_csv(cfg.output_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved LOSO-CV results to {cfg.output_csv}")
    print(res.head(10).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return res

if __name__ == "__main__":
    run()
