"""Choose pilot sites and download 30 m cells from Earth Engine. No errors are computed here.

Run: python -m geoval.fetch_sites england|netherlands
"""
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import numpy as np
from pyproj import Transformer

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[2]
SITE, CELL, PART = 9600, 30, 4800
AMSTERDAM = (4.73, 52.28, 5.08, 52.43)
SETUP = {"england": {"crs": "EPSG:27700", "box": (80000, 0, 660000, 660000), "region": 100000},
         "netherlands": {"crs": "EPSG:28992", "box": (10000, 305000, 280000, 620000), "region": 50000}}
COARSE = ["ref", "ref_share", "dtm", "glo30", "water"]


def reference(country):
    if country == "england":
        im = ee.Image("UK/EA/ENGLAND_1M_TERRAIN/2022")
        return im.select("dsm_first"), im.select("dtm")
    im = ee.Image(ee.ImageCollection("AHN/AHN4").first())
    return im.select("dsm"), im.select("dtm")


def choose(country, per_region=3, seed=42):
    s = SETUP[country]
    x0, y0, x1, y1 = s["box"]
    dsm, _ = reference(country)
    to_ll = Transformer.from_crs(s["crs"], 4326, always_xy=True)
    corners = [(x, y) for x in range(x0 // SITE * SITE, x1, SITE) for y in range(y0 // SITE * SITE, y1, SITE)]
    cover = dsm.mask().unmask(0).rename("cover")
    squares = [ee.Feature(ee.Geometry.Rectangle([x, y, x + SITE, y + SITE], s["crs"], False), {"x": x, "y": y}) for x, y in corners]
    kept = []
    for i in range(0, len(squares), 400):
        got = cover.reduceRegions(ee.FeatureCollection(squares[i:i + 400]), ee.Reducer.mean(), scale=300, crs=s["crs"])
        for f in got.getInfo()["features"]:
            p = f["properties"]
            if (p.get("mean") or 0) < 0.9:
                continue
            lon, lat = to_ll.transform([p["x"], p["x"] + SITE] * 2, [p["y"], p["y"], p["y"] + SITE, p["y"] + SITE])
            w, so, e, n = AMSTERDAM
            if country == "netherlands" and max(lon) > w and min(lon) < e and max(lat) > so and min(lat) < n:
                continue
            r = s["region"]
            kept.append({"x": p["x"], "y": p["y"], "cover": round(p["mean"], 3),
                         "region": f"{(p['x'] + SITE // 2) // r}_{(p['y'] + SITE // 2) // r}"})
    kept.sort(key=lambda t: (t["region"], t["x"], t["y"]))
    rng, sites = np.random.default_rng(seed), []
    for region in sorted({k["region"] for k in kept}):
        group = [k for k in kept if k["region"] == region]
        if len(group) >= per_region:
            sites += [group[i] for i in sorted(rng.choice(len(group), per_region, replace=False))]
    return kept, sites


def images(country):
    dsm, dtm = reference(country)
    crs = SETUP[country]["crs"]

    def mean(im):
        return im.reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=4096).reproject(crs=crs, scale=CELL)
    share = mean(dsm.mask().unmask(0).toFloat().setDefaultProjection(dsm.projection()))
    glo = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
    coarse = ee.Image.cat([mean(dsm), share, mean(dtm), glo.select("DEM").map(lambda i: i.resample("bilinear")).mosaic(),
                           glo.select("WBM").mosaic()]).rename(COARSE).toFloat().unmask(-9999)
    gem = ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1").select("dsm")
    return coarse, gem.map(lambda i: i.resample("bilinear")).mosaic().rename("gem11").toFloat().unmask(-9999)


def pixels(image, bands, crs, x, top, size, cell):
    n = size // cell
    request = {"expression": image, "fileFormat": "NUMPY_NDARRAY",
               "grid": {"dimensions": {"width": n, "height": n}, "crsCode": crs,
                        "affineTransform": {"scaleX": cell, "shearX": 0, "translateX": x, "shearY": 0, "scaleY": -cell, "translateY": top}}}
    for attempt in range(6):
        try:
            a = ee.data.computePixels(request)
            return np.stack([a[b] for b in bands]).astype("float32")
        except Exception as e:
            error = e
            time.sleep(4 * 2**attempt)
    raise error


def main(country):
    out = ROOT / "data/interim/pilot" / country
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "sites.json"
    if not listing.exists():
        kept, sites = choose(country)
        listing.write_text(json.dumps({"seed": 42, "accessed": date.today().isoformat(), "eligible": len(kept), "sites": sites}))
    info = json.loads(listing.read_text())
    sites, crs = info["sites"], SETUP[country]["crs"]
    print(country, "eligible", info["eligible"], "regions", len({s["region"] for s in sites}), "sites", len(sites), flush=True)
    coarse, fine = images(country)
    jobs = [(s, i, j) for s in sites for i in range(2) for j in range(2) if not (out / f"{s['x']}_{s['y']}_{i}{j}.npz").exists()]

    def one(job):
        s, i, j = job
        x, top = s["x"] + j * PART, s["y"] + SITE - i * PART
        try:
            a = pixels(coarse, COARSE, crs, x, top, PART, CELL)
            g = pixels(fine, ["gem11"], crs, x, top, PART, CELL // 2)[0]
        except Exception as e:
            return f"{s['x']}_{s['y']}_{i}{j}: {str(e)[:150]}"
        np.savez_compressed(out / f"{s['x']}_{s['y']}_{i}{j}.npz", coarse=a, gem11=g)
        return None

    start, failed = time.time(), []
    with ThreadPoolExecutor(10) as pool:
        for k, r in enumerate(pool.map(one, jobs), 1):
            if r:
                failed.append(r)
            if k % 20 == 0:
                print(country, k, "of", len(jobs), round(time.time() - start), "s", flush=True)
    print(country, "finished, failed parts:", len(failed), failed[:3], flush=True)
    return len(failed)


if __name__ == "__main__":
    ee.Initialize()
    sys.exit(1 if main(sys.argv[1]) else 0)
