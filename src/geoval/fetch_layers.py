"""Extra 30 m layers for the chosen sites: built-up share for all countries, and both products for France. No errors.

Run: python -m geoval.fetch_layers
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np

from geoval.fetch_sites import CELL, PART, ROOT, SETUP, SITE, pixels

CRS = {**{k: v["crs"] for k, v in SETUP.items()}, "france": "EPSG:2154", "france_second": "EPSG:2154"}


def built(crs):
    im = ee.Image(ee.ImageCollection("ESA/WorldCover/v200").first())
    return (im.eq(50).unmask(0).toFloat().setDefaultProjection(im.projection())
            .reduceResolution(ee.Reducer.mean(), maxPixels=256).reproject(crs=crs, scale=CELL).rename("built").toFloat().unmask(-9999))


def main():
    ee.Initialize()
    glo = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1")
    coarse = ee.Image.cat([glo.select("DEM").map(lambda i: i.resample("bilinear")).mosaic(), glo.select("WBM").mosaic()]
                          ).rename(["glo30", "water"]).toFloat().unmask(-9999)
    gem = (ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1_1").select("dsm")
           .map(lambda i: i.resample("bilinear")).mosaic().rename("gem11").toFloat().unmask(-9999))
    jobs = []
    for country, crs in CRS.items():
        folder = ROOT / "data/interim/pilot" / country
        for s in json.loads((folder / "sites.json").read_text())["sites"]:
            jobs.append((folder / f"{s['x']}_{s['y']}_layers.npz", country, crs, s))
    layer = {c: built(crs) for c, crs in CRS.items()}

    def one(job):
        path, country, crs, s = job
        if path.exists():
            return None
        n, h = SITE // CELL, PART // CELL
        out = {"built": np.empty((n, n), "float32")}
        if country.startswith("france"):
            out |= {"glo30": np.empty((n, n), "float32"), "water": np.empty((n, n), "float32"), "gem11": np.empty((2 * n, 2 * n), "float32")}
        try:
            for i in range(2):
                for j in range(2):
                    x, top = s["x"] + j * PART, s["y"] + SITE - i * PART
                    at = (slice(i * h, (i + 1) * h), slice(j * h, (j + 1) * h))
                    out["built"][at] = pixels(layer[country], ["built"], crs, x, top, PART, CELL)[0]
                    if country.startswith("france"):
                        out["glo30"][at], out["water"][at] = pixels(coarse, ["glo30", "water"], crs, x, top, PART, CELL)
                        out["gem11"][2 * i * h:2 * (i + 1) * h, 2 * j * h:2 * (j + 1) * h] = pixels(gem, ["gem11"], crs, x, top, PART, CELL // 2)[0]
        except Exception as e:
            return f"{path.name}: {str(e)[:150]}"
        np.savez_compressed(path, **out)
        return None
    start = time.time()
    with ThreadPoolExecutor(8) as pool:
        bad = [r for r in pool.map(one, jobs) if r]
    print("sites", len(jobs), "failed", len(bad), bad[:3], round(time.time() - start), "s")
    for country in CRS:
        share = [np.load(p) for p, c, _, _ in jobs if c == country and p.exists()]
        b = np.stack([z["built"] for z in share])
        print(country, "sites", len(share), "missing cells", int((b < 0).sum()), "built-up cells %.1f%%" % (100 * (b >= 0.5).mean()),
              "sites with any", int(((b >= 0.5).sum((1, 2)) > 0).sum()))
    return len(bad)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
