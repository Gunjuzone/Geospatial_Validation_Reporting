"""Does cutting the same land into more blocks, or changing region size, make the range look better?

Run: python -m geoval.split_check england|netherlands
"""
import json
import sys

import numpy as np

from geoval.pilot import CELL, N, PRODUCTS, ROOT, load_site
from geoval.fetch_sites import SITE
from geoval.transfer import transfer_range


def coverage(y, g):
    hit = 0
    for r in np.unique(g):
        t = transfer_range(y[g != r], g[g != r])
        hit += (np.abs(y[g == r] - t["center"]) <= t["half_width"]).sum()
    return hit / len(y)


def main(country):
    sites = json.loads((ROOT / "data/interim/pilot" / country / "sites.json").read_text())["sites"]
    data = [(s, load_site(country, s)) for s in sites]
    base = {"england": 100000, "netherlands": 50000}[country]
    record = []
    for p in PRODUCTS:
        for size, region in [(b, base) for b in (300, 600, 1200, 2400, 4800)] + [(2400, base // 2), (2400, base * 2)]:
            n, y, x0, y0 = size // CELL, [], [], []
            for s, a in data:
                shape = (N // n, n, N // n, n)
                ok = a["ok"].reshape(shape).sum((1, 3))
                e = np.where(a["ok"], a[p] - a["ref"], 0).reshape(shape).sum((1, 3))
                use = ok >= n * n / 2
                y.append(e[use] / ok[use])
                x0.append(np.full(use.sum(), (s["x"] + SITE // 2) // region))
                y0.append(np.full(use.sum(), (s["y"] + SITE // 2) // region))
            y, g = np.concatenate(y), np.concatenate(x0) * 1000 + np.concatenate(y0)
            t = transfer_range(y, g)
            record.append({"product": p, "block_m": size, "region_km": region // 1000, "blocks": len(y), "regions": t["regions"],
                           "naive_half": 1.96 * y.std(ddof=1) / np.sqrt(len(y)), "transfer_half": t["half_width"],
                           "sd_region": t["sd_region"], "coverage": coverage(y, g)})
            print({k: round(float(v), 3) if not isinstance(v, str) else v for k, v in record[-1].items()}, flush=True)
    out = ROOT / "outputs/runs" / f"2026-12-23_split_{country}.json"
    out.write_text(json.dumps(record, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
