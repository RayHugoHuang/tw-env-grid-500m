"""Parse raw MOENV/Airbox PM2.5 archives into standardized monthly hourly CSVs."""
import io, os, zipfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent

@dataclass(frozen=True)
class ProcessConfig:
    """Configuration for monthly Airbox archive parsing."""
    years: tuple = (2021, 2022, 2023, 2024, 2025)                                 # Target years to process
    station_csv: str = str(BASE_DIR / "MOENV_iot_station.csv")                    # Station ID -> (lon, lat) CSV
    raw_root: str = str(BASE_DIR / "raw")                                         # Root directory of YYYY/ archives
    output_root: str = str(BASE_DIR / "output/iot_data")                          # Output directory for monthly CSVs
    prefixes: tuple = ("moenviot_pm25_", "moenv_micro_pm25_", "epa_micro_pm25_")  # Known archive filename prefixes

CONFIG = ProcessConfig()

def load_station_coords(station_csv: str = CONFIG.station_csv) -> pd.DataFrame:
    """Load station deviceId -> (lon, lat) lookup table."""
    return pd.read_csv(station_csv, usecols=["deviceId", "lon", "lat"], dtype={"deviceId": str}, encoding="utf-8-sig")

def resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample raw station PM2.5 records to hourly averages with dynamic column detection."""
    id_col = "stationID" if "stationID" in df.columns else "deviceId"
    time_col = "phenomenonTime" if "phenomenonTime" in df.columns else "time"
    out = pd.DataFrame({
        "deviceId": df[id_col].astype(str),
        "time": pd.to_datetime(df[time_col], format="mixed", errors="coerce").dt.floor("h"),
        "PM2.5": pd.to_numeric(df["PM2.5"], errors="coerce"),
    })
    return out.dropna(subset=["time", "PM2.5"]).groupby(["deviceId", "time"], as_index=False)["PM2.5"].mean().round(2)

def parse_and_resample(file_obj, compression: str = "infer") -> pd.DataFrame:
    """Read a raw PM2.5 CSV stream and aggregate to hourly averages."""
    return resample_hourly(pd.read_csv(file_obj, dtype=str, compression=compression))

def read_daily_data(
    d: pd.Timestamp,
    m_zip: zipfile.ZipFile = None,
    m_zip_names: set = None,
    raw_root: str = ".",
    prefixes: tuple = CONFIG.prefixes,
) -> pd.DataFrame:
    """Locate and parse one day of PM2.5 data from daily or monthly zip archives."""
    d_str, ym_str, y_str = f"{d:%Y%m%d}", f"{d:%Y%m}", f"{d:%Y}"

    for prefix in prefixes:
        daily_path = os.path.join(raw_root, y_str, ym_str, f"{prefix}{d_str}.zip")
        if os.path.exists(daily_path):
            with zipfile.ZipFile(daily_path) as z:
                return parse_and_resample(z.open(z.namelist()[0]))

    if m_zip and m_zip_names:
        for prefix in prefixes:
            if (target := f"{ym_str}/{prefix}{d_str}.csv.gz") in m_zip_names:
                return parse_and_resample(m_zip.open(target), compression="gzip")
            if (target := f"{ym_str}/pm25/{prefix}{d_str}.csv") in m_zip_names:
                return parse_and_resample(m_zip.open(target))
            if (target := f"{ym_str}-pm25/{prefix}{d_str}.zip") in m_zip_names:
                with zipfile.ZipFile(io.BytesIO(m_zip.read(target))) as nz:
                    return parse_and_resample(nz.open(nz.namelist()[0]))
    return None

def process_monthly_pm25(
    start_date: str, end_date: str, output_dir: str, cfg: ProcessConfig = CONFIG, coords: pd.DataFrame = None
) -> None:
    """Aggregate raw daily archives into monthly hourly CSVs merged with coordinates."""
    coords = load_station_coords(cfg.station_csv) if coords is None else coords
    dates = pd.date_range(start_date, end_date)
    os.makedirs(output_dir, exist_ok=True)

    for m, grp in dates.groupby(dates.to_period("M")).items():
        ym = m.strftime("%Y%m")
        m_zip_path = os.path.join(cfg.raw_root, str(m.year), f"{ym}.zip")
        with ExitStack() as stack:
            m_zip = stack.enter_context(zipfile.ZipFile(m_zip_path)) if os.path.exists(m_zip_path) else None
            m_names = set(m_zip.namelist()) if m_zip else None
            records = [
                res for d in tqdm(grp, desc=f"Processing {ym}", leave=False)
                if (res := read_daily_data(d, m_zip, m_names, cfg.raw_root, cfg.prefixes)) is not None
            ]

        if not records:
            continue
        merged = pd.concat(records).groupby(["deviceId", "time"], as_index=False)["PM2.5"].mean().round(2)
        df = pd.merge(merged, coords, on="deviceId")[["time", "PM2.5", "lon", "lat"]]
        df = df[df["time"].dt.to_period("M") == m]
        out = os.path.join(output_dir, f"pm25_hourly_{ym}.csv")
        df.to_csv(out, index=False)
        tqdm.write(f"Saved: {os.path.basename(out)} ({len(df)} rows)")

def main(cfg: ProcessConfig = CONFIG) -> None:
    """Process all configured years of Airbox archives into monthly CSVs."""
    coords = load_station_coords(cfg.station_csv)
    for y in cfg.years:
        process_monthly_pm25(f"{y}-01-01", f"{y}-12-31", os.path.join(cfg.output_root, str(y)), cfg, coords)

if __name__ == "__main__":
    main()
