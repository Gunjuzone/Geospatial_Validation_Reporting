"""Draw French sites by rule and download LiDAR HD surface and terrain at 1 m.

Run: python -m geoval.fetch_france select | download      (download can be stopped and restarted)
"""
import csv
import hashlib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

from geoval.france import LAYER, WFS

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data/raw/france_lidar_hd_1m", ROOT / "data/interim/pilot/france"
PARIS = (2.22, 48.81, 2.47, 48.91)
SEED, KM = 42, 10


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return r.read()
        except Exception as e:
            error = e
            time.sleep(4 * 2**k)
    raise error


def index():
    """Every tile in the national index, saved once."""
    path = ROOT / "data/interim/france_index.json"
    if path.exists():
        return json.loads(path.read_text())
    page = 5000
    keep = "coordonnees_nw,systeme_altimetrique,date_debut_acquisition,date_fin_acquisition,url_mns,url_mnt"

    def one(start):
        q = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=LAYER, COUNT=page, STARTINDEX=start,
                 OUTPUTFORMAT="application/json", PROPERTYNAME=keep, SORTBY="coordonnees_nw")
        return [f["properties"] for f in json.loads(get(f"{WFS}?{urllib.parse.urlencode(q)}"))["features"]]
    q = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES=LAYER, RESULTTYPE="hits")
    total = int(re.search(rb'numberMatched="(\d+)"', get(f"{WFS}?{urllib.parse.urlencode(q)}"))[1])
    print("tiles in index", total, flush=True)
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for i, part in enumerate(pool.map(one, range(0, total, page)), 1):
            rows += part
            if i % 20 == 0:
                print(len(rows), flush=True)
    if len({r["coordonnees_nw"] for r in rows}) < 0.99 * total:
        print("warning: unique tiles", len({r["coordonnees_nw"] for r in rows}), "of", total)
    path.write_text(json.dumps(rows))
    return rows


def select():
    import ee
    ee.Initialize()
    tiles = {}
    for r in index():
        if r["systeme_altimetrique"] == "IGN69" and r["url_mns"] and r["url_mnt"]:
            x, y = (int(v) for v in r["coordonnees_nw"].split("-"))  # north-west corner, km
            tiles[(x, y - 1)] = r  # south-west corner
    count = {}
    for x, y in tiles:
        count[(x // KM * KM, y // KM * KM)] = count.get((x // KM * KM, y // KM * KM), 0) + 1
    to_ll = Transformer.from_crs(2154, 4326, always_xy=True)
    sites = []
    for (x, y), n in sorted(count.items()):
        if n < KM * KM:
            continue
        lon, lat = to_ll.transform([x * 1e3, (x + KM) * 1e3] * 2, [y * 1e3] * 2 + [(y + KM) * 1e3] * 2)
        if max(lon) > PARIS[0] and min(lon) < PARIS[2] and max(lat) > PARIS[1] and min(lat) < PARIS[3]:
            continue
        sites.append({"x": x * 1000 + 200, "y": y * 1000 + 200, "km": [x, y], "region": f"{x // 100}_{y // 100}"})
    slope = ee.Terrain.slope(ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic()
                             .setDefaultProjection("EPSG:4326", None, 100))
    for i in range(0, len(sites), 500):
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Rectangle([s["x"], s["y"], s["x"] + 9600, s["y"] + 9600], "EPSG:2154", False), {"k": i + j})
                                   for j, s in enumerate(sites[i:i + 500])])
        for f in slope.reduceRegions(fc, ee.Reducer.mean(), scale=300, crs="EPSG:2154").getInfo()["features"]:
            sites[f["properties"]["k"]]["slope"] = f["properties"].get("mean")
    by = {}
    for s in sites:
        by.setdefault(s["region"], []).append(s)
    by = {r: v for r, v in by.items() if len(v) >= 3}
    rank = sorted(by, key=lambda r: (-np.mean([s["slope"] for s in by[r]]), r))
    steep = rank[:len(rank) // 4]
    rest = sorted(rank[len(rank) // 4:])
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(sorted(steep), 3, replace=False)) + sorted(rng.choice(rest, 5, replace=False))
    picked = [by[r][i] for r in chosen for i in sorted(rng.choice(len(by[r]), 3, replace=False))]
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for s in picked:
        for dx in range(KM):
            for dy in range(KM):
                t = tiles[(s["km"][0] + dx, s["km"][1] + dy)]
                files.append({"site": f"{s['km'][0]}_{s['km'][1]}", "x": s["km"][0] + dx, "y": s["km"][1] + dy, "start": (t["date_debut_acquisition"] or "")[:10],
                              "end": (t["date_fin_acquisition"] or "")[:10], "mns": t["url_mns"], "mnt": t["url_mnt"]})
    (OUT / "sites.json").write_text(json.dumps({"seed": SEED, "accessed": date.today().isoformat(), "eligible": len(sites), "regions_eligible": len(by),
                                                "steep_regions": sorted(steep), "sites": picked}))
    (OUT / "files.json").write_text(json.dumps(files))
    print("candidate sites", len(sites), "regions", len(by), "steep quarter", len(steep))
    for s in picked:
        lon, lat = to_ll.transform(s["x"] + 4800, s["y"] + 4800)
        print(s["region"], "steep" if s["region"] in steep else "rest", s["km"], f"{lat:.2f} N {lon:.2f} E slope {s['slope']:.1f}")
    print("survey years", sorted({f["start"][:4] for f in files}), "files", 2 * len(files))


def good(path, x, y):
    try:
        with rasterio.open(path) as src:
            src.read(1)
            return src.shape == (1000, 1000) and abs(src.bounds.left - x * 1000) <= 1 and abs(src.bounds.bottom - y * 1000) <= 1
    except Exception:
        return False


def download():
    jobs = [(f, kind) for f in json.loads((OUT / "files.json").read_text()) for kind in ("mns", "mnt")]

    def one(job):
        f, kind = job
        path = RAW / f["site"] / f"{f['x']:04d}_{f['y']:04d}_{kind}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        url = re.sub(r"(WIDTH|HEIGHT)=2000", r"\1=1000", f[kind])
        for _ in range(4):
            if good(path, f["x"], f["y"]):
                return [f["site"], path.name, f["start"], f["end"], date.today().isoformat(), hashlib.sha256(path.read_bytes()).hexdigest(), url]
            try:
                part = path.with_suffix(".part")
                part.write_bytes(get(url, 3))
                part.replace(path)
            except Exception:
                time.sleep(10)
        return [f["site"], path.name, f["start"], f["end"], "", "", url]
    start, rows = time.time(), []
    with ThreadPoolExecutor(4) as pool:
        for i, r in enumerate(pool.map(one, jobs), 1):
            rows.append(r)
            if i in (20, 50) or i % 200 == 0:
                print(i, "of", len(jobs), round((time.time() - start) / 60, 1), "min", flush=True)
    with open(RAW / "manifest.csv", "w", newline="") as h:
        csv.writer(h).writerows([["site", "file", "survey_start", "survey_end", "accessed", "sha256", "url"]] + rows)
    bad = sum(not r[5] for r in rows)
    print("finished, failed files:", bad, flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(1 if {"select": select, "download": download}[sys.argv[1]]() else 0)
