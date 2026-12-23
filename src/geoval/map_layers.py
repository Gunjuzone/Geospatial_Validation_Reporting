"""Layers for the site map: one point per site with its mean error. France gets values only after its final run exists.

Run: python -m geoval.map_layers      then draw with gis/draw_map.py in ArcGIS Pro's Python
"""
import csv
import json

import numpy as np
from pyproj import Transformer

from geoval.final import OUT, load
from geoval.pilot import CRS, FOLDERS, PRODUCTS, ROOT


def main():
    rows = []
    for country in CRS:
        name = f"{country}_all" if (OUT / f"final_{country}_all/result.json").exists() else country
        sites = [s for f in FOLDERS.get(name, (name,)) for s in json.loads((ROOT / "data/interim/pilot" / f / "sites.json").read_text())["sites"]]
        done = (OUT / f"final_{name}/result.json").exists()
        d = load(name) if done else None
        to = Transformer.from_crs(CRS[country], 3035, always_xy=True)
        for i, s in enumerate(sites):
            x, y = to.transform(s["x"] + 4800, s["y"] + 4800)
            row = {"country": country, "region": s["region"], "x": round(x, 1), "y": round(y, 1), "site": i}
            for p in PRODUCTS:
                row[p] = round(float(np.mean(d["error"][p][i][d["ok"][i]], dtype=float)), 4) if done else -9999
            rows.append(row)
    with open(ROOT / "outputs/gis/sites.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0])
        w.writeheader()
        w.writerows(rows)
    for c in CRS:
        v = [r["gem11"] for r in rows if r["country"] == c]
        print(c, len(v), min(v), max(v))


if __name__ == "__main__":
    main()
