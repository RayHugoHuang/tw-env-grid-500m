"""Profile 72-hour weather forecast error curves (Open-Meteo previous-runs vs CWA CODiS observations)."""
from __future__ import annotations

import calendar, time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib, requests
import numpy as np
import pandas as pd
from tqdm import tqdm
matplotlib.use("Agg")
import matplotlib.pyplot as plt

API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
CHANNEL_UNITS: Dict[str, str] = {
    "Tx": "°C", "RH": "%", "StnPres": "hPa", "U": "m/s", "V": "m/s", "Precp": "mm/h", "GloblRad": "MJ/m²",
}
CHANNELS: Tuple[str, ...] = tuple(CHANNEL_UNITS)
SCALAR_MAP: Tuple[Tuple[str, str, float], ...] = (
    ("Tx", "temperature_2m", 1.0),
    ("RH", "relative_humidity_2m", 1.0),
    ("StnPres", "surface_pressure", 1.0),
    ("Precp", "precipitation", 1.0),
    ("GloblRad", "shortwave_radiation", 0.0036),
)
CORE_OBS_COLS: Tuple[str, ...] = tuple(c for c, _, _ in SCALAR_MAP) + ("WS", "WD")
OM_RAW_VARS: Tuple[str, ...] = tuple(v for _, v, _ in SCALAR_MAP) + ("wind_speed_10m", "wind_direction_10m")
DAY_SUFFIXES: Tuple[str, ...] = ("", "_previous_day1", "_previous_day2", "_previous_day3")

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class ProfileConfig:
    """User-editable settings for 72h forecast error profiling."""
    parquet_dir: Path = BASE_DIR / "output/parquet"                                   # Yearly Parquet & station_meta dir
    cache_dir: Path = BASE_DIR / "output/openmeteo_cache"                             # Per-chunk resumable Parquet cache
    merged_parquet: Path = BASE_DIR / "output/openmeteo_prev_runs_2024_2024.parquet"  # Combined forecast cache
    output_csv: Path = BASE_DIR / "output/forecast_error_72h.csv"                     # Per-channel, per-lead error CSV
    output_png: Path = BASE_DIR / "output/forecast_error_72h.png"                     # 72h error growth curves figure
    years: Tuple[int, ...] = (2024,)                                                  # Training years (exclude 2025)
    months: Tuple[int, ...] = tuple(range(1, 13))                                     # Months to fetch per year (1..12)
    lat_min: float = 21.5                                                             # Southern latitude bound (deg N)
    lat_max: float = 25.5                                                             # Northern latitude bound (deg N)
    lon_min: float = 120.0                                                            # Western longitude bound (deg E)
    lon_max: float = 122.0                                                            # Eastern longitude bound (deg E)
    min_coverage: float = 0.90                                                        # Min non-NaN coverage (7 channels)
    n_stations: int = 80                                                              # Spatially dispersed station count
    max_lead_h: int = 72                                                              # Max forecast lead time (1..72 h)
    pause_sec: float = 6.5                                                            # Delay between chunks (<600/min)
    timeout_sec: float = 90.0                                                         # HTTP request timeout (s)
    max_retries: int = 5                                                              # Max retries on 429/5xx/timeout
    globlrad_min_mj: float = 0.01                                                     # Daytime GloblRad filter (MJ/m^2)
    overwrite_cache: bool = False                                                     # True to rebuild chunk cache

CONFIG = ProfileConfig()

def wind_uv(ws: np.ndarray, wd_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind speed (m/s) and direction (deg) into (U, V) float32 components."""
    ws_f, rad = np.asarray(ws, dtype=np.float64), np.deg2rad(np.asarray(wd_deg, dtype=np.float64))
    return (-ws_f * np.sin(rad)).astype(np.float32), (-ws_f * np.cos(rad)).astype(np.float32)

def select_stations(cfg: ProfileConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Select n_stations spatially dispersed stations with high 7-channel coverage and return (stations, obs_df)."""
    meta = pd.read_parquet(cfg.parquet_dir / "station_meta.parquet", columns=["station_id", "lat", "lon"])
    meta["station_id"] = meta["station_id"].astype(str).str.strip()
    meta = meta.dropna(subset=["lat", "lon"]).drop_duplicates(subset=["station_id"])
    meta = meta[meta["lat"].between(cfg.lat_min, cfg.lat_max) & meta["lon"].between(cfg.lon_min, cfg.lon_max)]

    obs = pd.concat(
        [pd.read_parquet(cfg.parquet_dir / f"codis_hourly_{y}.parquet",
                         columns=["timestamp", "station_id", *CORE_OBS_COLS]) for y in cfg.years],
        ignore_index=True,
    )
    obs["station_id"] = obs["station_id"].astype(str).str.strip()
    cov = obs[obs["station_id"].isin(meta["station_id"])].groupby("station_id")[list(CORE_OBS_COLS)].apply(
        lambda g: g.notna().mean()
    ).min(axis=1)
    eligible = (
        meta[meta["station_id"].isin(cov[cov >= cfg.min_coverage].index)]
        .assign(coverage=lambda d: d["station_id"].map(cov))
        .sort_values(["coverage", "station_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    assert len(eligible) > 0, f"No stations meet min_coverage={cfg.min_coverage}"

    # Greedy farthest-point sampling in (lat, lon) for uniform island-wide coverage
    coords = eligible[["lat", "lon"]].to_numpy(dtype=np.float64)
    chosen, min_d2 = [0], np.sum((coords - coords[0]) ** 2, axis=1)
    for _ in range(min(cfg.n_stations, len(eligible)) - 1):
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((coords - coords[nxt]) ** 2, axis=1))

    stations = eligible.iloc[chosen].reset_index(drop=True)
    obs = obs[obs["station_id"].isin(stations["station_id"])].copy()
    obs["U"], obs["V"] = wind_uv(obs["WS"].to_numpy(), obs["WD"].to_numpy())
    return stations, obs[["timestamp", "station_id", *CHANNELS]]

def fetch_month_day_chunk(session: requests.Session, stations: pd.DataFrame, year: int, month: int,
                          day_offset: int, cfg: ProfileConfig) -> Tuple[pd.DataFrame, bool]:
    """Fetch all stations for one (year, month, day_offset) in a single batched Open-Meteo request."""
    cache_path = cfg.cache_dir / f"chunk_{year}{month:02d}_d{day_offset}_n{len(stations)}.parquet"
    if cache_path.exists() and not cfg.overwrite_cache:
        return pd.read_parquet(cache_path), False

    suf = DAY_SUFFIXES[day_offset]
    start_date = f"{year}-{month:02d}-01"
    end_date = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"
    params = {
        "latitude": ",".join(f"{x:.5f}" for x in stations["lat"]),
        "longitude": ",".join(f"{x:.5f}" for x in stations["lon"]),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(f"{v}{suf}" for v in OM_RAW_VARS),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    payload = None
    for attempt in range(cfg.max_retries):
        try:
            resp = session.get(API_URL, params=params, timeout=cfg.timeout_sec)
        except requests.RequestException as exc:
            wait = min(10.0 * (attempt + 1), 60.0)
            tqdm.write(f"Request error ({start_date} d{day_offset}): {exc}, retrying in {wait:.0f}s...")
            time.sleep(wait)
            continue
        if resp.status_code == 200:
            payload = resp.json()
            break
        if resp.status_code == 429:
            msg = resp.text[:200]
            assert "Daily" not in msg and "Hourly" not in msg, f"Quota reached (re-run later to resume): {msg}"
            time.sleep(65.0 if "Minutely" in msg else min(30.0 * (attempt + 1), 120.0))
            continue
        assert resp.status_code >= 500, f"HTTP {resp.status_code} ({start_date} d{day_offset}): {resp.text[:200]}"
        time.sleep(5.0 * (attempt + 1))
    assert payload is not None, f"Failed {start_date} d{day_offset} after {cfg.max_retries} retries"

    items = payload if isinstance(payload, list) else [payload]
    assert len(items) == len(stations), f"Expected {len(stations)} locations, got {len(items)}"
    rows = []
    for sid, item in zip(stations["station_id"], items):
        h = item["hourly"]
        t_utc = pd.to_datetime(h["time"])
        u, v = wind_uv(h[f"wind_speed_10m{suf}"], h[f"wind_direction_10m{suf}"])
        rec = {
            "station_id": sid,
            "timestamp": (t_utc + pd.Timedelta(hours=8)).to_numpy(),
            "utc_hour": t_utc.hour.to_numpy(dtype=np.int16),
            "day_offset": np.int8(day_offset),
            "U": u,
            "V": v,
            **{ch: np.asarray(h[f"{om}{suf}"], dtype=np.float32) * np.float32(sc) for ch, om, sc in SCALAR_MAP},
        }
        rows.append(pd.DataFrame(rec))

    df = pd.concat(rows, ignore_index=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(cache_path)
    return df, True

def compute_error_stats(obs_df: pd.DataFrame, fcst_df: pd.DataFrame, cfg: ProfileConfig) -> pd.DataFrame:
    """Compute per-channel error metrics (bias, MAE, RMSE, std, P10/P50/P90, AR(1) rho) for lead_h = 1..max_lead_h."""
    lead_h = fcst_df["day_offset"].to_numpy(dtype=np.int32) * 24 + fcst_df["utc_hour"].to_numpy(dtype=np.int32)
    valid_h = (lead_h >= 1) & (lead_h <= cfg.max_lead_h)
    fcst = fcst_df.loc[valid_h].assign(lead_h=lead_h[valid_h])
    merged = pd.merge(fcst, obs_df, on=["station_id", "timestamp"], how="inner", suffixes=("_pred", "_obs"))
    assert len(merged) > 0, "No overlapping (station_id, timestamp) rows between Open-Meteo and CWA"

    err_df = merged[["station_id", "lead_h"]].assign(
        init_time=merged["timestamp"] - pd.Timedelta(hours=8) - pd.to_timedelta(merged["lead_h"], unit="h")
    )
    for ch in CHANNELS:
        pred = merged[f"{ch}_pred"].to_numpy(dtype=np.float32)
        obs = merged[f"{ch}_obs"].to_numpy(dtype=np.float32)
        err = pred - obs
        if ch == "GloblRad":
            err = np.where((obs > cfg.globlrad_min_mj) | (pred > cfg.globlrad_min_mj), err, np.nan)
        err_df[ch] = err

    err_df = err_df.sort_values(["station_id", "init_time", "lead_h"]).reset_index(drop=True)
    same_run = (
        (err_df["station_id"] == err_df["station_id"].shift(1))
        & (err_df["init_time"] == err_df["init_time"].shift(1))
        & (err_df["lead_h"] == err_df["lead_h"].shift(1) + 1)
    ).to_numpy()

    lead_vals = err_df["lead_h"].to_numpy()
    h_indices = [(h, np.flatnonzero(lead_vals == h)) for h in range(1, cfg.max_lead_h + 1)]
    rows = []
    for ch in CHANNELS:
        e_all = err_df[ch].to_numpy(dtype=np.float64)
        p_all = np.where(same_run, np.r_[np.nan, e_all[:-1]], np.nan)
        for h, idx in h_indices:
            ev, pv = e_all[idx], p_all[idx]
            e = ev[~np.isnan(ev)]
            if len(e) == 0:
                continue
            ae = np.abs(e)
            ap10, ap50, ap90 = np.percentile(ae, [10, 50, 90])
            ep10, ep90 = np.percentile(e, [10, 90])
            ok = ~np.isnan(ev) & ~np.isnan(pv)
            rho = float(np.corrcoef(ev[ok], pv[ok])[0, 1]) if ok.sum() >= 10 else np.nan
            rows.append({
                "channel": ch, "lead_h": h, "n_samples": int(len(e)),
                "bias": float(np.mean(e)), "mae": float(np.mean(ae)),
                "rmse": float(np.sqrt(np.mean(e ** 2))), "std": float(np.std(e)),
                "abs_p10": float(ap10), "abs_p50": float(ap50), "abs_p90": float(ap90),
                "err_p10": float(ep10), "err_p90": float(ep90), "ar1_rho": rho,
            })

    stats = pd.DataFrame(rows)
    num_cols = [c for c in stats.columns if c not in ("channel", "lead_h", "n_samples")]
    stats[num_cols] = stats[num_cols].round(5)
    return stats

def plot_error_curves(stats: pd.DataFrame, out_png: Path, n_stations: int, years: Tuple[int, ...]) -> None:
    """Plot 72-hour forecast error growth (RMSE, MAE, P10-P90 abs diff band) for all 7 channels."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), sharex=True)
    axes_flat = axes.ravel()
    for idx, ch in enumerate(CHANNELS):
        ax = axes_flat[idx]
        sub = stats[stats["channel"] == ch].sort_values("lead_h")
        h = sub["lead_h"].to_numpy()
        ax.fill_between(h, sub["abs_p10"], sub["abs_p90"], color="#4C72B0", alpha=0.2, label="Abs Diff P10–P90")
        ax.plot(h, sub["rmse"], color="#C44E52", lw=1.8, label="RMSE")
        ax.plot(h, sub["mae"], color="#4C72B0", lw=1.6, label="MAE")
        ax.plot(h, sub["abs_p50"], color="#55A868", lw=1.2, ls="--", label="Median AE (P50)")
        ax.set_title(f"{ch} ({CHANNEL_UNITS[ch]}) | AR(1) ρ={sub['ar1_rho'].mean():.2f}", fontsize=10.5)
        ax.grid(True, alpha=0.3)
        if idx >= 4:
            ax.set_xlabel("Forecast Lead Time (hours)")
        if idx % 4 == 0:
            ax.set_ylabel("Error")

    axes_flat[7].axis("off")
    axes_flat[7].legend(*axes_flat[0].get_legend_handles_labels(), loc="center", frameon=True, fontsize=10)
    yr_str = f"{min(years)} - {max(years)}" if len(years) > 1 else str(years[0])
    fig.suptitle(f"72h Weather Forecast Error vs CWA Observations ({yr_str}, N={n_stations} stations)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def run_profiling(cfg: ProfileConfig = CONFIG) -> pd.DataFrame:
    """Execute end-to-end station selection, batched Open-Meteo download, error computation, and plotting."""
    stations, obs_df = select_stations(cfg)
    tasks = [(y, m, d) for y in cfg.years for m in cfg.months for d in range(len(DAY_SUFFIXES))]
    print(f"Selected {len(stations)} stations; fetching {len(tasks)} batched monthly chunks...")

    chunks: List[pd.DataFrame] = []
    with requests.Session() as session:
        for i, (y, m, d) in enumerate(tqdm(tasks, desc="Open-Meteo chunks")):
            df_c, fetched = fetch_month_day_chunk(session, stations, y, m, d, cfg)
            chunks.append(df_c)
            if fetched and i < len(tasks) - 1 and cfg.pause_sec > 0:
                time.sleep(cfg.pause_sec)

    fcst_df = pd.concat(chunks, ignore_index=True)
    cfg.merged_parquet.parent.mkdir(parents=True, exist_ok=True)
    fcst_df.to_parquet(cfg.merged_parquet, index=False)

    stats = compute_error_stats(obs_df, fcst_df, cfg)
    cfg.output_csv.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(cfg.output_csv, index=False)
    plot_error_curves(stats, cfg.output_png, len(stations), cfg.years)
    print(f"Saved: {cfg.output_csv} ({len(stats)} rows), {cfg.output_png}, {cfg.merged_parquet}")
    return stats

if __name__ == "__main__":
    run_profiling(CONFIG)
