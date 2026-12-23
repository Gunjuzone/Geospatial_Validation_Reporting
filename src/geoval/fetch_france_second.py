"""Second set of French sites. The first 24 sites are only read, never written.

Run: python -m geoval.fetch_france_second select | download | check | average      (download can be stopped and restarted)
"""
import json
import sys
from datetime import date

import numpy as np
from pyproj import Transformer

from geoval import fetch_france as first
from geoval import france_check, france_ref

SEED = 43
RAW, OUT = first.ROOT / "data/raw/france_lidar_hd_1m_second", first.ROOT / "data/interim/pilot/france_second"


def candidates(rows):
    """Tiles by south-west corner and candidate sites by region, by the rule and in the order of the first draw."""
    km, tiles, count = first.KM, {}, {}
    for r in rows:
        if r["systeme_altimetrique"] == "IGN69" and r["url_mns"] and r["url_mnt"]:
            x, y = (int(v) for v in r["coordonnees_nw"].split("-"))
            tiles[(x, y - 1)] = r
    for x, y in tiles:
        k = (x // km * km, y // km * km)
        count[k] = count.get(k, 0) + 1
    to_ll, w, by = Transformer.from_crs(2154, 4326, always_xy=True), first.PARIS, {}
    for (x, y), n in sorted(count.items()):
        if n < km * km:
            continue
        lon, lat = to_ll.transform([x * 1e3, (x + km) * 1e3] * 2, [y * 1e3] * 2 + [(y + km) * 1e3] * 2)
        if max(lon) > w[0] and min(lon) < w[2] and max(lat) > w[1] and min(lat) < w[3]:
            continue
        region = f"{x // 100}_{y // 100}"
        by.setdefault(region, []).append({"x": x * 1000 + 200, "y": y * 1000 + 200, "km": [x, y], "region": region})
    return tiles, sum(map(len, by.values())), {r: v for r, v in by.items() if len(v) >= 3}


def draw(by, steep, exclude, seed):
    """Three steep regions and five others, three sites in each."""
    a = sorted(r for r in by if r in steep and r not in exclude)
    b = sorted(r for r in by if r not in steep and r not in exclude)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(a, 3, replace=False)) + sorted(rng.choice(b, 5, replace=False))
    return [by[r][i] for r in chosen for i in sorted(rng.choice(len(by[r]), 3, replace=False))], (len(a), len(b))


def select():
    if (OUT / "sites.json").exists():
        raise SystemExit("already drawn: one draw, no redraws")
    old = json.loads((first.OUT / "sites.json").read_text())
    steep = set(old["steep_regions"])
    tiles, eligible, by = candidates(first.index())
    again, _ = draw(by, steep, set(), first.SEED)
    same = [s["km"] for s in again] == [s["km"] for s in old["sites"]]
    print("candidate sites", eligible, "regions", len(by), "steep", len(steep & set(by)), "first draw repeated exactly:", same)
    if not same or eligible != old["eligible"] or len(by) != old["regions_eligible"]:
        raise SystemExit("the first draw was not reproduced: nothing drawn")
    used = {s["region"] for s in old["sites"]}
    picked, left = draw(by, steep, used, SEED)
    print("regions left: steep %d, rest %d" % left)
    files = []
    for s in picked:
        for dx in range(first.KM):
            for dy in range(first.KM):
                x, y = s["km"][0] + dx, s["km"][1] + dy
                t = tiles[(x, y)]
                files.append({"site": f"{s['km'][0]}_{s['km'][1]}", "x": x, "y": y, "start": (t["date_debut_acquisition"] or "")[:10],
                              "end": (t["date_fin_acquisition"] or "")[:10], "mns": t["url_mns"], "mnt": t["url_mnt"]})
    OUT.mkdir(parents=True)
    (OUT / "files.json").write_text(json.dumps(files))
    (OUT / "sites.json").write_text(json.dumps({"seed": SEED, "drawn": date.today().isoformat(), "index_accessed": old["accessed"], "excluded_regions": sorted(used),
                                                "steep_regions": sorted(steep), "sites": picked}))
    to_ll = Transformer.from_crs(2154, 4326, always_xy=True)
    for s in picked:
        lon, lat = to_ll.transform(s["x"] + 4800, s["y"] + 4800)
        print(s["region"], "steep" if s["region"] in steep else "rest", s["km"], f"{lat:.2f} N {lon:.2f} E")
    print("survey years", sorted({f["start"][:4] for f in files}), "files", 2 * len(files))


def main(step):
    if step == "select":
        return select()
    for module in (first, france_check, france_ref):  # same code, new folders
        module.RAW, module.OUT = RAW, OUT
    RAW.mkdir(parents=True, exist_ok=True)
    return {"download": first.download, "check": france_check.main, "average": france_ref.main}[step]()


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
