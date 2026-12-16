"""Stream SEGIS boundary GML and export TM2 + WGS84 centroids to CSV."""
import csv, sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from shapely.geometry import Polygon
from shapely.ops import unary_union

from grid_config import COORDS_PATH, GML_PATH, tm2_to_wgs84

NS = {"sta": "http://standards.moi.gov.tw/schema/sta", "gml": "http://www.opengis.net/gml"}

@dataclass(frozen=True)
class ParseGmlConfig:
    """Configuration for SEGIS GML centroid extraction."""
    gml_path: Path = GML_PATH        # Input SEGIS boundary GML file
    coords_path: Path = COORDS_PATH  # Output CSV path for centroids
    log_every: int = 10000           # Progress print interval (features)

CONFIG = ParseGmlConfig()

def parse_polygons(elem) -> list:
    """Extract valid Shapely polygons from GML coordinates elements."""
    elems = elem.findall(".//gml:coordinates", NS) or elem.findall(".//coordinates")
    polys = []
    for ce in elems:
        if not ce.text:
            continue
        pts = [tuple(map(float, p.split(","))) for p in ce.text.strip().split() if p.count(",") == 1]
        if len(pts) >= 3:
            poly = Polygon(pts)
            if poly.is_valid:
                polys.append(poly)
    return polys

def main(cfg: ParseGmlConfig = CONFIG) -> None:
    """Stream SEGIS GML boundaries and export TM2 + WGS84 centroids to CSV."""
    sys.stdout.reconfigure(encoding="utf-8")
    print("Parsing GML and writing coordinates to CSV...")

    with open(cfg.coords_path, "w", encoding="utf-8", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=["CODEBASE", "TM2_X", "TM2_Y", "lon", "lat"])
        writer.writeheader()
        root, count, written = None, 0, 0

        for event, elem in ET.iterparse(cfg.gml_path, events=("start", "end")):
            if event == "start":
                if root is None:
                    root = elem
                continue
            if not elem.tag.endswith("STA_最小統計區"):
                continue

            count += 1
            if count % cfg.log_every == 0:
                print(f"Processed {count} GML features...")

            code_elem = elem.find(".//sta:代碼", NS)
            if code_elem is None:
                code_elem = elem.find(".//代碼")
            if code_elem is not None and code_elem.text:
                code = code_elem.text.strip()
                polys = parse_polygons(elem)
                if polys:
                    centroid = unary_union(polys).centroid
                    lon, lat = tm2_to_wgs84(centroid.x, centroid.y)
                    writer.writerow({"CODEBASE": code, "TM2_X": centroid.x, "TM2_Y": centroid.y, "lon": lon, "lat": lat})
                    written += 1

            elem.clear()
            if root is not None:
                root.clear()

    print(f"Done. Total features: {count}, exported: {written} -> {cfg.coords_path}")

if __name__ == "__main__":
    main()
