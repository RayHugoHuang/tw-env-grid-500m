"""Automated CWA CODiS hourly weather downloader and time-sorted Parquet builder."""
from __future__ import annotations

import tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import requests
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
CORE_COLUMNS: Tuple[str, ...] = ("Tx", "RH", "StnPres", "WS", "WD", "Precp", "GloblRad")

@dataclass(frozen=True)
class Config:
    """User-editable download and Parquet aggregation settings."""
    station_list: Path = BASE_DIR / "weather_sta_list.csv"     # Input station metadata CSV
    output_dir: Path = BASE_DIR / "output"                     # Root directory for CSV and Parquet outputs
    start_date: str = "2021-01-01"                             # Inclusive start date (YYYY-MM-DD)
    end_date: str = "2025-12-31"                               # Inclusive end date (YYYY-MM-DD)
    station_types: Optional[Sequence[str]] = None              # None = all; CSV kinds or CODiS types (cwb/agr/auto_*)
    station_ids: Optional[Sequence[str]] = None                # None = all, or e.g. ["466920", "C0A520"]
    columns: Optional[Sequence[str]] = CORE_COLUMNS            # Target feature columns; None = keep all columns
    max_stations: Optional[int] = None                         # Set an integer (e.g. 5) for quick testing
    workers: int = 4                                           # Concurrent download threads
    timeout: int = 60                                          # HTTP request timeout in seconds
    retries: int = 3                                           # Retry attempts on transient HTTP errors
    backoff: float = 1.5                                       # Exponential retry backoff factor
    pause: float = 0.5                                         # Seconds to sleep between monthly requests
    overwrite: bool = True                                     # True to re-download existing CSV files
    keep_flags: bool = False                                   # True to keep CODiS *f quality-flag columns
    clean_values: bool = True                                  # True to clean Precp=-9.8 -> 0.0 and invalid negatives
    skip_parquet: bool = False                                 # True to skip yearly Parquet and station_meta generation
    aggregate_only: bool = False                               # True to only build Parquet from existing CSVs

CONFIG = Config()
CODIS_API = "https://codis.cwa.gov.tw/api"
HEADERS = {
    "content-type": "application/x-www-form-urlencoded; charset=UTF-8",
    "x-requested-with": "XMLHttpRequest",
    "referer": "https://codis.cwa.gov.tw/StationData",
    "user-agent": "cwa-codis-hourly-downloader/2.3",
}
ALIASES = {
    "StationPressure.Instantaneous": "StnPres", "SeaLevelPressure.Instantaneous": "SeaPres",
    "AirTemperature.Instantaneous": "Tx", "DewPointTemperature.Instantaneous": "Td",
    "RelativeHumidity.Instantaneous": "RH", "WindSpeed.Mean": "WS", "WindDirection.Mean": "WD",
    "PeakGust.Maximum": "WSGust", "PeakGust.Direction": "WDGust",
    "Precipitation.Accumulation": "Precp", "PrecipitationDuration.Total": "PrecpHour",
    "SunshineDuration.Total": "SunShine", "GlobalSolarRadiation.Accumulation": "GloblRad",
    "Visibility.Instantaneous": "Visb", "UVIndex.Accumulation": "UVI",
    "TotalCloudAmount.Instantaneous": "CloudAmount",
    **{f"SoilTemperatureAt{d}cm.Instantaneous": f"TxSoil{d}cm" for d in (0, 5, 10, 20, 30, 50, 100, 200)},
}
FALLBACK_TYPES = {"署屬有人站": "cwb", "農業站": "agr", "署屬自動站": "auto"}
TEMP_PREFIXES = ("Tx", "Td", "AirTemperature", "DewPointTemperature", "SoilTemperature")
_tls = threading.local()

def get_session(cfg: Config) -> requests.Session:
    """Return a thread-local HTTP session configured with retries and connection pooling."""
    if not hasattr(_tls, "session"):
        s = requests.Session()
        s.headers.update(HEADERS)
        retry = Retry(
            total=cfg.retries,
            backoff_factor=cfg.backoff,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
        )
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8))
        _tls.session = s
    return _tls.session

def norm_type(sid: str, raw: str) -> str:
    """Normalize CODiS station attribute into the exact API stn_type parameter."""
    if raw != "auto":
        return raw
    return "auto_C0" if sid.startswith("C0") else ("auto_C1" if sid.startswith("C1") else "autotypeA")

def is_str_col(col: str) -> bool:
    """Return True if a column should be stored as string rather than float64."""
    return col == "station_id" or col.endswith(("f", "Time"))

def iter_months(start: date, end: date) -> Iterator[Tuple[date, date]]:
    """Yield inclusive (month_start, month_end) date ranges covering [start, end]."""
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)  # Jump safely to 1st of next month
        cur_end = min(nxt - timedelta(days=1), end)
        yield cur, cur_end
        cur = cur_end + timedelta(days=1)

def col_str(df: pd.DataFrame, name: str) -> pd.Series:
    """Safely extract a stripped string Series from a DataFrame column."""
    if name not in df.columns:
        return pd.Series("", index=df.index, dtype="object")
    return df[name].fillna("").astype(str).str.strip()

def fetch_codis_types(cfg: Config) -> Dict[str, str]:
    """Fetch live station_id -> stn_type mapping from the CODiS station_list API."""
    try:
        r = get_session(cfg).get(f"{CODIS_API}/station_list", timeout=cfg.timeout)
        r.raise_for_status()
        mapping: Dict[str, str] = {}
        for group in r.json().get("data", []):
            raw_type = str(group.get("stationAttribute", ""))
            for item in group.get("item", []):
                if sid := str(item.get("stationID", "")).strip():
                    mapping[sid] = norm_type(sid, raw_type)
        return mapping
    except requests.RequestException as exc:
        print(f"[WARN] CODiS station_list unavailable ({exc}); using CSV fallback.")
        return {}

def load_metadata(cfg: Config, codis_types: Dict[str, str]) -> pd.DataFrame:
    """Load station metadata from CSV, resolve CODiS types, and apply ID/type filters."""
    df = pd.read_csv(cfg.station_list, encoding="utf-8-sig")
    assert "站號" in df.columns, f"Missing required column '站號' in {cfg.station_list}"
    df = df.drop_duplicates(subset=["站號"])
    sids, kinds = col_str(df, "站號"), col_str(df, "站種")
    stn_types = [codis_types.get(s) or norm_type(s, FALLBACK_TYPES.get(k, "auto")) for s, k in zip(sids, kinds)]

    meta = pd.DataFrame({
        "station_id": sids,
        "station_name": col_str(df, "站名"),
        "station_kind": kinds,
        "stn_type": stn_types,
        "lon": pd.to_numeric(df.get("經度"), errors="coerce"),
        "lat": pd.to_numeric(df.get("緯度"), errors="coerce"),
        "altitude_m": pd.to_numeric(df.get("海拔高度(m)"), errors="coerce"),
        "city": col_str(df, "城市"),
        "start_date": pd.to_datetime(df.get("資料起始日期"), errors="coerce"),
        "end_date": pd.to_datetime(df.get("撤站日期"), errors="coerce"),
    })
    if cfg.station_ids:
        meta = meta[meta["station_id"].isin({s.strip() for s in cfg.station_ids})]
    if cfg.station_types:
        allowed = {t.strip() for t in cfg.station_types}
        meta = meta[meta["station_kind"].isin(allowed) | meta["stn_type"].isin(allowed)]
    return meta.reset_index(drop=True)

def build_tasks(meta: pd.DataFrame, start: date, end: date, limit: Optional[int]) -> List[Tuple[str, str, int, date, date]]:
    """Expand active stations into per-(station, year) download tasks within [start, end]."""
    active = []
    for r in meta.itertuples(index=False):
        s = max(r.start_date.date() if pd.notna(r.start_date) else start, start)
        e = min(r.end_date.date() if pd.notna(r.end_date) else end, end)
        if s <= e:
            active.append((r.station_id, r.stn_type, s, e))
    if limit is not None:
        active = active[:limit]

    tasks: List[Tuple[str, str, int, date, date]] = []
    for sid, stype, s, e in active:
        for yr in range(s.year, e.year + 1):
            tasks.append((sid, stype, yr, max(s, date(yr, 1, 1)), min(e, date(yr, 12, 31))))
    return tasks

def parse_payload(payload: Dict[str, object], cfg: Config) -> pd.DataFrame:
    """Flatten a CODiS hourly JSON payload into a normalized, sentinel-cleaned DataFrame."""
    entries = ((payload.get("data") or [{}])[0].get("dts") or [])
    if not entries:
        return pd.DataFrame()
    df = pd.json_normalize(entries, sep=".")
    if "DataTime" not in df.columns:
        return pd.DataFrame()
    if not cfg.keep_flags:
        df = df.loc[:, [c for c in df.columns if not c.endswith("f")]]

    rename_map = {
        c: ("timestamp" if c == "DataTime" else ALIASES.get(c, c.replace(" ", "_").replace("/", "_")))
        for c in df.columns
    }
    df.rename(columns=rename_map, inplace=True)
    if cfg.columns is not None:
        df = df.loc[:, ["timestamp"] + [c for c in cfg.columns if c in df.columns]]

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    is_2359 = (ts.dt.hour == 23) & (ts.dt.minute == 59)  # CODiS encodes 24:00 as 23:59 -> shift to next 00:00
    df["timestamp"] = ts.where(~is_2359, ts + pd.Timedelta(minutes=1))
    df = df[df["timestamp"].notna()].copy()

    if cfg.clean_values:
        for col in df.columns:
            if col == "timestamp" or is_str_col(col):
                continue
            s = pd.to_numeric(df[col], errors="coerce")
            if col == "Precp":
                s = s.mask(np.isclose(s, -9.8, atol=1e-6), 0.0)  # CODiS trace precipitation sentinel -> 0.0
            invalid = s <= -50.0 if col.startswith(TEMP_PREFIXES) else s < 0.0  # Negative CODiS error codes -> NaN
            df[col] = s.mask(invalid, np.nan)
    return df

def download_task(task: Tuple[str, str, int, date, date], cfg: Config) -> Tuple[str, List[Dict[str, object]]]:
    """Download one station-year of hourly observations and write it atomically to CSV."""
    sid, stype, yr, s_day, e_day = task
    out = cfg.output_dir / "csv" / str(yr) / f"{sid}_{yr}.csv"
    if out.exists() and not cfg.overwrite:
        return "skipped", []

    session, frames, fails = get_session(cfg), [], []
    for cs, ce in iter_months(s_day, e_day):
        req_data = {
            "date": f"{cs}T00:00:00.000+08:00",
            "type": "report_date",
            "stn_ID": sid,
            "stn_type": stype,
            "start": f"{cs}T00:00:00",
            "end": f"{ce}T23:59:59",
        }
        try:
            r = session.post(f"{CODIS_API}/station", data=req_data, timeout=cfg.timeout)
            r.raise_for_status()
            if not (frame := parse_payload(r.json(), cfg)).empty:
                frames.append(frame)
        except Exception as exc:
            fails.append({
                "station_id": sid,
                "stn_type": stype,
                "year": yr,
                "chunk_start": cs.isoformat(),
                "chunk_end": ce.isoformat(),
                "error": str(exc),
            })
        if cfg.pause > 0:
            time.sleep(cfg.pause)

    if not frames:
        return ("failed" if fails else "empty"), fails

    df = pd.concat(frames, ignore_index=True, sort=False).sort_values("timestamp").drop_duplicates("timestamp")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".csv.tmp")
    cols = ["timestamp"] + sorted(c for c in df.columns if c != "timestamp")
    df.loc[:, cols].to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(out)
    return ("partial" if fails else "ok"), fails

def build_year_parquet(cfg: Config, year: int) -> Optional[Path]:
    """Aggregate one year of station CSVs into a (timestamp, station_id)-sorted Parquet file."""
    csvs = sorted((cfg.output_dir / "csv" / str(year)).glob(f"*_{year}.csv"))
    if not csvs:
        return None

    if cfg.columns is not None:
        ordered = ["timestamp", "station_id"] + list(cfg.columns)
    else:
        col_set = set()
        for path in csvs:
            for col in pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns:
                if col != "timestamp" and (cfg.keep_flags or not col.endswith("f")):
                    col_set.add(col)
        ordered = ["timestamp", "station_id"] + sorted(col_set)

    str_cols = [c for c in ordered[1:] if is_str_col(c)]
    num_cols = [c for c in ordered[1:] if not is_str_col(c)]
    fields = [pa.field("timestamp", pa.timestamp("us"))]
    for col in ordered[1:]:
        fields.append(pa.field(col, pa.string() if is_str_col(col) else pa.float64()))
    schema = pa.schema(fields)

    pq_dir = cfg.output_dir / "parquet"
    pq_dir.mkdir(parents=True, exist_ok=True)
    out = pq_dir / f"codis_hourly_{year}.parquet"
    tmp_out = out.with_suffix(".parquet.tmp")

    # Monthly disk buckets keep memory low and produce time-sorted monthly row groups.
    with tempfile.TemporaryDirectory() as td:
        bdir, writers = Path(td), {}
        try:
            for path in tqdm(csvs, desc=f"Bucketing {year}", unit="file"):
                df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
                if df.empty:
                    continue
                df["station_id"] = path.stem.rsplit("_", 1)[0]
                df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
                df = df[df["timestamp"].notna()].reindex(columns=ordered)
                for col in str_cols:
                    df[col] = df[col].where(df[col].notna(), None).astype("string")
                for col in num_cols:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                ym_key = df["timestamp"].dt.year * 100 + df["timestamp"].dt.month
                for ym, grp in df.groupby(ym_key, sort=False):
                    if ym not in writers:
                        writers[ym] = pq.ParquetWriter(bdir / f"{ym}.parquet", schema, compression="snappy")
                    writers[ym].write_table(pa.Table.from_pandas(grp, schema=schema, preserve_index=False))
        finally:
            for w in writers.values():
                w.close()

        with pq.ParquetWriter(tmp_out, schema, compression="zstd") as fw:
            for ym in tqdm(sorted(writers), desc=f"Sorting {year}", unit="month"):
                mdf = pd.read_parquet(bdir / f"{ym}.parquet").sort_values(["timestamp", "station_id"], kind="mergesort")
                fw.write_table(pa.Table.from_pandas(mdf, schema=schema, preserve_index=False))

    tmp_out.replace(out)
    return out

def run(cfg: Config = CONFIG) -> None:
    """Execute the full download and yearly Parquet aggregation pipeline."""
    start_day, end_day = date.fromisoformat(cfg.start_date), date.fromisoformat(cfg.end_date)
    assert start_day <= end_day, "start_date must be <= end_date"

    meta = load_metadata(cfg, {} if cfg.aggregate_only else fetch_codis_types(cfg))
    if not cfg.aggregate_only:
        tasks = build_tasks(meta, start_day, end_day, cfg.max_stations)
        print(f"Planned {len(tasks)} station-year tasks ({cfg.start_date} to {cfg.end_date}).")
        counts = {"ok": 0, "skipped": 0, "empty": 0, "partial": 0, "failed": 0}
        fails: List[Dict[str, object]] = []
        with ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as pool:
            futures = [pool.submit(download_task, t, cfg) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(tasks), desc="Downloading", unit="task"):
                st, f = fut.result()
                counts[st] += 1
                fails.extend(f)
        print("Download summary:", counts)
        if fails:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(fails).to_csv(cfg.output_dir / "failed_tasks.csv", index=False, encoding="utf-8-sig")

    if not cfg.skip_parquet:
        pq_dir = cfg.output_dir / "parquet"
        pq_dir.mkdir(parents=True, exist_ok=True)
        meta.to_parquet(pq_dir / "station_meta.parquet", index=False, compression="zstd")
        for yr in range(start_day.year, end_day.year + 1):
            if out := build_year_parquet(cfg, yr):
                print(f"Wrote {out}")

if __name__ == "__main__":
    run()
