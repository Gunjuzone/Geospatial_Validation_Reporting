"""French LiDAR reference: average the 1 m surface and terrain tiles of each site to 30 m, and check them. No errors.

Run: python -m geoval.france_ref      (heights stay in NGF-IGN69; pilot.load_site converts them)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import rasterio

from geoval.fetch_france import KM, OUT, RAW

EDGE, CELL = 200, 30  # m


def average(z, k=CELL):
    """Mean of valid 1 m cells and their share, per k by k cell."""
    n = z.shape[0] // k
    ok = np.isfinite(z)
    share = ok.reshape(n, k, n, k).mean((1, 3))
    total = np.where(ok, z, 0.0).reshape(n, k, n, k).sum((1, 3))
    return np.divide(total, share * k * k, out=np.full((n, n), np.nan), where=share > 0), share


def mosaic(folder, km, kind):
    """10 km square at 1 m, row 0 in the north."""
    z = np.full((KM * 1000, KM * 1000), np.nan, "float32")
    for i in range(KM):
        for j in range(KM):
            x, y = km[0] + j, km[1] + KM - 1 - i
            with rasterio.open(folder / f"{x:04d}_{y:04d}_{kind}.tif") as src:
                a = src.read(1).astype("float32")
                if src.nodata is not None:
                    a[a == src.nodata] = np.nan
            a[(a < -100) | (a > 5000)] = np.nan
            z[i * 1000:(i + 1) * 1000, j * 1000:(j + 1) * 1000] = a
    return z


def build(site):
    folder, inner = RAW / f"{site['km'][0]}_{site['km'][1]}", slice(EDGE, KM * 1000 - EDGE)
    ref, share = average(mosaic(folder, site["km"], "mns")[inner, inner])
    dtm, dtm_share = average(mosaic(folder, site["km"], "mnt")[inner, inner])
    np.savez_compressed(OUT / f"{site['x']}_{site['y']}_ref.npz", ref=ref.astype("float32"), ref_share=share.astype("float32"),
                        dtm=np.where(dtm_share >= 0.5, dtm, np.nan).astype("float32"))
    above = (ref - dtm)[(share >= 0.95) & (dtm_share >= 0.95)]
    return {"region": site["region"], "km": site["km"], "valid %": 100 * (share >= 0.95).mean(), "dtm valid %": 100 * (dtm_share >= 0.95).mean(),
            "height range": [np.nanmin(ref), np.nanmax(ref)], "below terrain %": 100 * (above < -0.3).mean(), "open %": 100 * (above < 0.3).mean(),
            "median above": np.median(above)}


def main():
    sites = json.loads((OUT / "sites.json").read_text())["sites"]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(build, sites):
            print({k: np.round(v, 2).tolist() if not isinstance(v, str) else v for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    sys.exit(main())
