"""Reproduce Google's England figures for GEM-15 v1.0 (commit 4b61cfb) from downloaded cells.

Run: python -m geoval.reproduce_england tiles | cells | score
"""
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np
from pyproj import Transformer

from geoval.datum import CDN, EGM2008, GRIDS, sample_grid

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/interim/england_reproduction"
LIDAR, GEM = "UK/EA/ENGLAND_1M_TERRAIN/2022", "projects/climate-and-sustainability/assets/"
BANDS = ["ref", "gem10", "gem11", "glo30", "alos", "nasa"]
SEED, LIMIT, CELL = 42, 1000, 15


def lidar():
    im = ee.Image(LIDAR)
    return im.select("dsm_first").updateMask(im.select("dtm").neq(0))


def tiles():
    """Google's sampling: a seeded sample in every GEM-15 tile that meets the LiDAR bounding box."""
    im = ee.Image(LIDAR)
    grid = ee.ImageCollection(GEM + "gem-15_v1").filterBounds(im.geometry().bounds()).map(lambda i: ee.Feature(i.geometry()))
    n = grid.size()
    per_tile = ee.Number(LIMIT).divide(n).ceil().max(1)
    ref = lidar()
    points = grid.map(lambda f: ref.sample(region=f.geometry(), scale=CELL, numPixels=per_tile, seed=SEED, geometries=True)).flatten()
    squares = points.limit(LIMIT).map(lambda f: f.set("lon", f.geometry().coordinates().get(0), "lat", f.geometry().coordinates().get(1))
                                      .setGeometry(f.geometry().buffer(750).bounds()))
    found = squares.getInfo()["features"]
    rows = [{"lon": f["properties"]["lon"], "lat": f["properties"]["lat"], "ring": f["geometry"]["coordinates"][0]} for f in found]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tiles.json").write_text(json.dumps(rows))
    print("GEM-15 tiles met:", n.getInfo(), "points per tile:", per_tile.getInfo(), "sample tiles:", len(rows))


def stack():
    """All surfaces in their own height systems. Products are bilinear, LiDAR is averaged, as in Google's code."""
    def mosaic(asset, band):
        return ee.ImageCollection(asset).select(band).map(lambda i: i.resample("bilinear")).mosaic()
    ref = lidar().reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=2048).reproject(crs="EPSG:3857", scale=CELL)
    return ee.Image.cat([ref, mosaic(GEM + "gem-15_v1", "dsm"), mosaic(GEM + "gem-15_v1_1", "dsm"),
                         mosaic("COPERNICUS/DEM/GLO30_2024_1", "DEM"), mosaic("JAXA/ALOS/AW3D30/V4_1", "DSM"),
                         ee.Image("NASA/NASADEM_HGT/001").select("elevation").resample("bilinear")]).rename(BANDS).toFloat().unmask(-9999)


def cells():
    """Save every tile as an array (band, row, column). Finished tiles are skipped."""
    rows, image = json.loads((OUT / "tiles.json").read_text()), stack()
    project = Transformer.from_crs(4326, 3857, always_xy=True)

    def one(k):
        path = OUT / f"tile_{k:04d}.npy"
        if path.exists():
            return None
        x, y = project.transform(*np.array(rows[k]["ring"]).T)
        # Cells whose centers fall inside the square, on the grid Earth Engine uses.
        c0, c1 = np.ceil(min(x) / CELL - 0.5), np.floor(max(x) / CELL - 0.5)
        r0, r1 = np.ceil(-max(y) / CELL - 0.5), np.floor(-min(y) / CELL - 0.5)
        request = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
                   "grid": {"dimensions": {"width": int(c1 - c0 + 1), "height": int(r1 - r0 + 1)}, "crsCode": "EPSG:3857",
                            "affineTransform": {"scaleX": CELL, "shearX": 0, "translateX": c0 * CELL,
                                                "shearY": 0, "scaleY": -CELL, "translateY": -r0 * CELL}}}
        for attempt in range(5):
            try:
                a = ee.data.computePixels(request)
                np.save(path, np.stack([a[b] for b in BANDS]).astype("float32"))
                return None
            except Exception as e:
                error = str(e)[:200]
                time.sleep(4 * 2**attempt)
        return k, error

    start, failed = time.time(), []
    with ThreadPoolExecutor(12) as pool:
        for i, r in enumerate(pool.map(one, range(len(rows))), 1):
            if r:
                failed.append(r)
            if i % 100 == 0:
                print(i, "of", len(rows), "tiles,", round(time.time() - start), "s", flush=True)
    print("failed:", len(failed), failed[:3])
    return len(failed)


def tile_stats(d, bins):
    dev = np.abs(d - np.median(d))
    return len(d), d.mean(), d.var(), np.histogram(np.minimum(dev, 99.999), bins)[0]


def pooled(n, m, v, h, width):
    c = np.cumsum(h)
    nmad = 1.4826 * (np.searchsorted(c, c[-1] / 2) + 0.5) * width
    return {"me": (n * m).sum() / n.sum(), "drmse": np.sqrt((n * v).sum() / n.sum()),
            "rmse": np.sqrt((n * (v + m**2)).sum() / n.sum()), "nmad": nmad}


def score():
    rows = json.loads((OUT / "tiles.json").read_text())
    lon, lat = np.array([r["lon"] for r in rows]), np.array([r["lat"] for r in rows])
    n_uk, n08 = sample_grid(GRIDS["england"], lon, lat, CDN), sample_grid(EGM2008, lon, lat, CDN)
    n96 = sample_grid("us_nga_egm96_15.tif", lon, lat, CDN)
    width, bins = 0.01, np.linspace(0, 100, 10001)
    runs = {"v1.0 GEM-15": ("gem10", n_uk - n96, 0 * n96), "v1.0 GLO-30": ("glo30", n_uk - n96, n08 - n96),
            "v1.1 GEM-15": ("gem11", n_uk - n08, 0 * n96), "v1.1 GLO-30": ("glo30", n_uk - n08, 0 * n96)}
    stats, used = {k: [] for k in runs}, []
    for k in range(len(rows)):
        a = np.load(OUT / f"tile_{k:04d}.npy")
        ok = (a > -9000).all(0)
        if ok.sum() < 10:
            continue
        used.append(k)
        for name, (band, to_ref, to_dem) in runs.items():
            d = (a[BANDS.index(band)][ok].astype(float) + to_dem[k]) - (a[0][ok].astype(float) + to_ref[k])
            stats[name].append(tile_stats(d, bins))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(used), (2000, len(used)))
    result = {"tiles_used": len(used), "runs": {}}
    for name, s in stats.items():
        n, m, v, h = (np.array(q, float) for q in zip(*s))
        boot = [pooled(n[i], m[i], v[i], np.bincount(i, minlength=len(n)) @ h, width) for i in draws]
        result["cells"] = int(n.sum())
        result["runs"][name] = {q: [round(float(x), 3) for x in (val, *np.percentile([b[q] for b in boot], [2.5, 97.5]))]
                                for q, val in pooled(n, m, v, h.sum(0), width).items()}
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print("tiles used", result["tiles_used"], "cells", result["cells"])
    for name, r in result["runs"].items():
        print(name, "  ".join(f"{q} {x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]" for q, x in r.items()))


if __name__ == "__main__":
    ee.Initialize()
    sys.exit({"tiles": tiles, "cells": cells, "score": score}[sys.argv[1]]() or 0)
