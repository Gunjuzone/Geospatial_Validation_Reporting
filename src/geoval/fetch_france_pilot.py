"""Download French LiDAR HD surface tiles for the pilot and average them to 30 m. No errors are computed.

Run: python -m geoval.fetch_france_pilot   (safe to stop and restart: finished tiles are skipped)
"""
import csv
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import rasterio

from geoval.france import GRID_CRS, average_to_grid, list_tiles

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM = ROOT / "data/raw/france_lidar_hd", ROOT / "data/interim/france_30m"
# South, west, north, east search boxes. The fullest 10 by 10 km window inside each box is used.
AREAS = {"beauce": (47.9, 1.2, 48.5, 2.0), "chartreuse": (45.2, 5.65, 45.5, 5.95)}
SIDE = 10


def pick_window(tiles):
    """Fullest SIDE by SIDE window of tiles; ties go to the most south-western one."""
    at = {tuple(int(v) for v in t["id"].split("-")): t for t in tiles if t["url_dsm"] and t["heights"] == "IGN69"}
    xs, ys = [k[0] for k in at], [k[1] for k in at]
    best = max(((x, y) for x in range(min(xs), max(xs) + 1) for y in range(min(ys), max(ys) + 1)),
               key=lambda o: (sum(o[0] <= x < o[0] + SIDE and o[1] <= y < o[1] + SIDE for x, y in at), -o[1], -o[0]))
    return [t for (x, y), t in sorted(at.items()) if best[0] <= x < best[0] + SIDE and best[1] <= y < best[1] + SIDE]


def valid(path):
    """True if the file opens and every pixel can be read."""
    try:
        with rasterio.open(path) as src:
            src.read(1)
            # IGN names EPSG:2154 in the file but omits the code, so check the grid and position directly.
            x, y = (int(v) * 1000 for v in path.name.split("_")[0].split("-"))
            return src.shape == (2000, 2000) and abs(src.bounds.left - x) <= 1 and abs(src.bounds.top - y) <= 1
    except Exception:
        return False


def fetch(tile, folder):
    path = folder / f"{tile['id']}_mns.tif"
    if not (path.exists() and valid(path)):
        for attempt in range(4):
            try:
                part = path.with_suffix(".part")
                with urllib.request.urlopen(tile["url_dsm"], timeout=180) as r:
                    part.write_bytes(r.read())
                if not valid(part):
                    raise ValueError("invalid tile")
                part.replace(path)
                break
            except Exception as e:
                error = e
                time.sleep(5 * (attempt + 1))
        else:
            return {**tile, "file": "", "sha256": "", "error": str(error)[:120]}
    return {**tile, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "error": ""}


def main():
    failed = 0
    for area, box in AREAS.items():
        tiles = pick_window(list_tiles(*box))
        folder = RAW / area
        folder.mkdir(parents=True, exist_ok=True)
        print(area, "tiles selected:", len(tiles), flush=True)
        with ThreadPoolExecutor(3) as pool:
            rows = []
            for row in pool.map(lambda t: fetch(t, folder), tiles):
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(area, len(rows), "of", len(tiles), flush=True)
        with open(folder / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["accessed"] + list(rows[0]))
            w.writeheader()
            w.writerows({"accessed": date.today().isoformat(), **r} for r in rows)
        good = [folder / r["file"] for r in rows if r["file"]]
        failed += len(rows) - len(good)
        mean, _, transform = average_to_grid(good, src_crs="EPSG:2154")
        INTERIM.mkdir(parents=True, exist_ok=True)
        with rasterio.open(INTERIM / f"{area}_dsm_ign69.tif", "w", driver="GTiff", height=mean.shape[0], width=mean.shape[1],
                           count=1, dtype="float32", crs=GRID_CRS, transform=transform, nodata=np.nan, compress="deflate") as d:
            d.write(mean.astype("float32"), 1)
        print(area, "done:", len(good), "tiles,", int(np.isfinite(mean).sum()), "cells of 30 m, heights",
              round(float(np.nanmin(mean)), 1), "to", round(float(np.nanmax(mean)), 1), "m", flush=True)
    print("failed tiles:", failed, flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
