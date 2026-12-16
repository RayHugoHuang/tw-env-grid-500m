"""Unified pipeline runner for Taiwan static gridded features."""
import argparse

import build_grid_h5, get_TEDS, parse_gml, process_dsm, verify_h5

PIPELINES = {
    "gml": {
        "desc": "Extract centroids from SEGIS boundary GML to CSV",
        "in": "raw/mini_statistic_area/U0200_GML.gml",
        "out": "raw/mini_statistic_area/codebase_coordinates.csv",
        "func": parse_gml.main,
    },
    "landuse_pop": {
        "desc": "Grid SEGIS land use (9 categories) & population density",
        "in": "raw/landuse/*.csv, raw/population_density/*.csv, codebase_coordinates.csv",
        "out": "output/landuse_pop.h5",
        "func": build_grid_h5.main,
    },
    "teds": {
        "desc": "Aggregate TEDS 13 emission inventory (8 pollutants)",
        "in": "raw/TEDS13/*.dbf",
        "out": "output/TEDS13.h5",
        "func": get_TEDS.main,
    },
    "dsm": {
        "desc": "Stream-bin MOI 100 m DSM point cloud to 500 m grid",
        "in": "raw/TW_DSM/**/*100MDSM/*.grd",
        "out": "output/dsm_500m.h5",
        "func": process_dsm.get_dsm,
    },
    "verify": {
        "desc": "Validate HDF5 array shapes and generate all 4 visualization PNGs",
        "in": "output/*.h5",
        "out": "assets/*.png",
        "func": verify_h5.main,
    },
}

def run(steps: list) -> None:
    """Execute selected pipeline steps sequentially."""
    for name in steps:
        step = PIPELINES[name]
        print(f"\n>>> Running [{name}]: {step['desc']}")
        print(f"    In:  {step['in']}\n    Out: {step['out']}")
        step["func"]()

if __name__ == "__main__":
    all_keys = list(PIPELINES.keys())
    parser = argparse.ArgumentParser(description="Pipeline runner for Taiwan static gridded features")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=all_keys + ["all"],
        default=["landuse_pop", "teds", "verify"],
        help="Steps to run (default: landuse_pop teds verify; use 'all' for full build)",
    )
    args = parser.parse_args()
    run(all_keys if "all" in args.steps else args.steps)
