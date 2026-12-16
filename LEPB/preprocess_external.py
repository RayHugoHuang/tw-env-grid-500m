"""Standardize municipal LEPB air quality observations into uniform 24-hour station CSVs."""
import glob, os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ("PM2.5", "PM10", "O3", "NO2", "CO", "SO2")
NA_VALUES = ("#", "NR", "*", "x", "A", " ", "")
CITY_KEY_MAP = {"台北": "taipei", "桃園": "taoyuan", "台中": "taichung", "高雄": "kaohsiung"}

@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for LEPB raw station data standardization."""
    year: int = 2025                                      # Target calendar year
    raw_dir: str = str(BASE_DIR / "raw")                  # Root directory of municipal raw folders
    site_csv: str = str(BASE_DIR / "local_sitecoor.csv")  # Station metadata & city mapping (SSOT)
    out_dir: str = str(BASE_DIR / "output/external/2025") # Output directory for standardized station CSVs
    features: tuple = FEATURES                            # Standardized pollutant channels
    na_values: tuple = NA_VALUES                          # Missing-value sentinel tokens

CONFIG = PreprocessConfig()

def load_city_stations(site_csv: str) -> dict:
    """Load city -> station list mapping from local_sitecoor.csv."""
    df = pd.read_csv(site_csv, usecols=["sitename", "city"], encoding="utf-8-sig")
    mapping = {}
    for city_zh, grp in df.groupby("city"):
        key = CITY_KEY_MAP.get(str(city_zh).strip())
        if key:
            mapping[key] = grp["sitename"].astype(str).tolist()
    return mapping

def save_station(site: str, df: pd.DataFrame, out_dir: str, date_strs: list, features: tuple) -> None:
    """Align station observations with a full (date x feature x 24h) template and save CSV."""
    hours = list(range(24))
    idx = pd.MultiIndex.from_product([date_strs, list(features)], names=["日期", "測項"])
    grid = pd.DataFrame(np.nan, index=idx, columns=hours, dtype=np.float64)

    if not df.empty:
        sub = df.copy()
        sub.columns = [int(c) if str(c).isdigit() else c for c in sub.columns]
        hour_cols = [h for h in hours if h in sub.columns]
        for h in hour_cols:
            sub[h] = pd.to_numeric(sub[h], errors="coerce")
        sub = sub.drop_duplicates(subset=["日期", "測項"], keep="last").set_index(["日期", "測項"])[hour_cols]
        grid.update(sub)

    out = grid.reset_index()
    out.insert(0, "測站", site)
    out.to_csv(os.path.join(out_dir, f"{site}.csv"), encoding="utf-8-sig", index=False)

def process_taipei(base_dir: str, stations: list, out_dir: str, date_strs: list, cfg: PreprocessConfig) -> None:
    """Parse Taipei .ods monthly archives into standardized station CSVs."""
    ods_files = sorted(glob.glob(os.path.join(base_dir, "*.ods")))
    if not ods_files:
        return
    dfs = [pd.read_excel(f, engine="odf") for f in tqdm(ods_files, desc="Loading Taipei .ods")]
    df = pd.concat(dfs, ignore_index=True)
    df["測站"] = df["測站"].astype(str).str.replace("站", "", regex=False)
    dt = pd.to_datetime(df["日期"])
    df["日期"], df["小時"] = dt.dt.strftime("%Y-%m-%d"), dt.dt.hour
    melted = df.melt(id_vars=["測站", "日期", "小時"], value_vars=list(cfg.features), var_name="測項", value_name="值")
    melted["值"] = pd.to_numeric(melted["值"].astype(str).str.strip(), errors="coerce")
    pivoted = melted.pivot(index=["測站", "日期", "測項"], columns="小時", values="值").reset_index()

    for site in tqdm(stations, desc="Saving Taipei sites"):
        save_station(site, pivoted[pivoted["測站"] == site], out_dir, date_strs, cfg.features)

def process_taoyuan(base_dir: str, stations: list, out_dir: str, date_strs: list, cfg: PreprocessConfig) -> None:
    """Parse Taoyuan .xlsx dataset into standardized station CSVs."""
    xlsx_files = sorted(glob.glob(os.path.join(base_dir, "*.xlsx")))
    if not xlsx_files:
        return
    df = pd.read_excel(xlsx_files[0])
    df["測站"] = (
        df["測站"].astype(str)
        .str.replace("(局)", "", regex=False)
        .str.replace("新興國小", "新興", regex=False)
    )
    df["日期"] = pd.to_datetime(df["日期"]).dt.strftime("%Y-%m-%d")

    for site in tqdm(stations, desc="Saving Taoyuan sites"):
        save_station(site, df[df["測站"] == site], out_dir, date_strs, cfg.features)

def process_taichung(base_dir: str, stations: list, out_dir: str, date_strs: list, cfg: PreprocessConfig) -> None:
    """Parse Taichung tab-delimited Big5 .xls files into standardized station CSVs."""
    na_vals = list(cfg.na_values)
    for site in tqdm(stations, desc="Processing Taichung sites"):
        files = sorted(glob.glob(os.path.join(base_dir, site, "**", "*.xls"), recursive=True))
        dfs = []
        for path in files:
            sub = pd.read_csv(
                path, sep="\t", encoding="big5",
                usecols=lambda x: x in ("日期", "測項") or x.isdigit(),
                na_values=na_vals,
            )
            sub["日期"] = pd.to_datetime(sub["日期"]).dt.strftime("%Y-%m-%d")
            dfs.append(sub)
        save_station(site, pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(), out_dir, date_strs, cfg.features)

def process_kaohsiung(base_dir: str, stations: list, out_dir: str, date_strs: list, cfg: PreprocessConfig) -> None:
    """Parse Kaohsiung CP950 per-pollutant .csv files into standardized station CSVs."""
    na_vals = list(cfg.na_values)
    for site in tqdm(stations, desc="Processing Kaohsiung sites"):
        files = sorted(glob.glob(os.path.join(base_dir, site, "**", "*.csv"), recursive=True))
        dfs = []
        for path in files:
            with open(path, "r", encoding="cp950") as f:
                header_parts = f.readline().split(",")
            if len(header_parts) < 2 or "：" not in header_parts[1]:
                continue
            feat = header_parts[1].split("：", 1)[1].strip()
            sub = pd.read_csv(path, skiprows=1, encoding="cp950", na_values=na_vals, skipinitialspace=True)
            sub = sub.rename(columns={sub.columns[0]: "日期"})
            sub = sub[sub["日期"].astype(str).str.match(r"^\d{4}/\d{2}/\d{2}")]
            if sub.empty:
                continue
            sub["日期"] = pd.to_datetime(sub["日期"]).dt.strftime("%Y-%m-%d")
            sub["測項"] = feat
            dfs.append(sub)
        save_station(site, pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(), out_dir, date_strs, cfg.features)

CITY_PARSERS = {
    "taipei": process_taipei,
    "taoyuan": process_taoyuan,
    "taichung": process_taichung,
    "kaohsiung": process_kaohsiung,
}

def main(cfg: PreprocessConfig = CONFIG) -> None:
    """Run all registered municipal parsers for the configured year."""
    date_strs = pd.date_range(f"{cfg.year}-01-01", f"{cfg.year}-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    city_stations = load_city_stations(cfg.site_csv)
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"Output directory: {cfg.out_dir}")

    for city, parser in CITY_PARSERS.items():
        stations = city_stations.get(city, [])
        if stations:
            print(f"Processing {city} ({len(stations)} stations)...")
            parser(os.path.join(cfg.raw_dir, city), stations, cfg.out_dir, date_strs, cfg)

if __name__ == "__main__":
    main()
