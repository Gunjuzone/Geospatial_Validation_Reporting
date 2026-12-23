"""Extent and area of the test sites, for the data table. Reads site corners and valid-cell masks only."""
import numpy as np
from pyproj import Transformer

from geoval.final import load
from geoval.pilot import CRS

SIDE = 9600  # m
total = np.zeros(3)
for name in ("england", "netherlands", "france_all", "france", "france_second"):
    d = load(name)
    x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
    e = np.concatenate([x, x + SIDE, x, x + SIDE]); n = np.concatenate([y, y, y + SIDE, y + SIDE])
    lon, lat = Transformer.from_crs(CRS["france" if name.startswith("france") else name], 4326, always_xy=True).transform(e, n)
    overlap = sum((abs(x[i] - x[j]) < SIDE) and (abs(y[i] - y[j]) < SIDE) for i in range(len(x)) for j in range(i))
    cell = (SIDE / d["ok"].shape[-1]) ** 2 / 1e6
    a = np.array([len(x) * SIDE**2 / 1e6, d["ok"].sum() * cell, d["open"].sum() * cell])
    if name in ("england", "netherlands", "france_all"):
        total += a
    print(name, len(x), "sites", d["ok"].shape, "| lat %.2f to %.2f lon %.2f to %.2f" % (lat.min(), lat.max(), lon.min(), lon.max()),
          "| km2 sampled %.0f, compared %.0f, open ground %.0f" % tuple(a), "| overlapping pairs", overlap, "| cells compared", int(d["ok"].sum()))
print("total km2", total.round())
