"""Jumps at the 1 km tile edges of the French surface model, before any error is computed. Reads LiDAR only.

Ratio: median height change across a tile edge, divided by the median change between neighboring cells elsewhere. 1 means no seam.
Run: python -m geoval.france_quality france|france_second
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from geoval import fetch_france, fetch_france_second
from geoval.france_ref import mosaic

SETS = {"france": fetch_france, "france_second": fetch_france_second}


def seam(z, tile=1000):
    ratios = []
    for a in (z, z.T):
        step = np.abs(np.diff(a, axis=1))
        edge = np.zeros(step.shape[1], bool)
        edge[tile - 1::tile] = True
        ratios.append(np.nanmedian(step[:, edge]) / np.nanmedian(step[:, ~edge][:, ::7]))
    return ratios


def one(which, site):
    return site["region"], site["km"], np.round(seam(mosaic(SETS[which].RAW / f"{site['km'][0]}_{site['km'][1]}", site["km"], "mns")), 2).tolist()


def main(which):
    sites = json.loads((SETS[which].OUT / "sites.json").read_text())["sites"]
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(partial(one, which), sites))
    for f in found:
        print(*f)
    v = [r for f in found for r in f[2]]
    print("lowest and highest ratio", min(v), max(v))


if __name__ == "__main__":
    main(sys.argv[1])
