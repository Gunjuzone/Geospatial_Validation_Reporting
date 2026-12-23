"""Counts from saved runs: first 8, new 8 and all 16 French regions. Computes no new result."""
import json

import numpy as np

RUNS = "outputs/runs/"
load = lambda f: json.load(open(f"{RUNS}{f}/result.json"))
holds = lambda q: q["coverage_95"][1] >= 0.95  # the coverage interval reaches 95%
RANGES = ("pixel", "rmse", "plain block", "transfer", "spatial", "spatial, ordinary")
fixed = {c: load(f"final_{c}") for c in ("england", "netherlands")}

for name in ("france", "france_second", "france_all"):
    r = load(f"final_{name}")
    print("\n=====", name)
    t = {k: v["all"] for k, v in r["ranges"].items()}
    for n in RANGES:
        cov = [100 * q[n]["coverage"] for q in t.values()]
        gem = [100 * q[n]["coverage"] for k, q in t.items() if k.startswith("gem11 all")]
        print(f"{n:18s} coverage {min(cov):.1f} to {max(cov):.1f}; GEM-15 all land {min(gem):.1f} to {max(gem):.1f}; holds {sum(holds(q[n]) for q in t.values())} of {len(t)};"
              f" lowest interval end {100 * min(q[n]['coverage_95'][0] for q in t.values()):.0f}; worst region {100 * min(q[n]['worst_region'] for q in t.values()):.0f}")
    pool = {"France": t} | {c: {k: v["all"] for k, v in f["ranges"].items()} for c, f in fixed.items()}
    for other in ("rmse", "plain block"):
        won = {c: sum(q["transfer"]["interval_score"] < q[other]["interval_score"] for q in s.values()) for c, s in pool.items()}
        print("transfer scores better than", other, won, "total", sum(won.values()), "of", sum(map(len, pool.values())))
    for third in ("flattest third", "steepest third"):
        for p in ("gem11", "glo30"):
            v = [q[third]["transfer"] for k, q in r["ranges"].items() if k.startswith(p + " all")]
            print(third, p, "all land %.0f to %.0f" % (100 * min(x["coverage"] for x in v), 100 * max(x["coverage"] for x in v)), "wholly below 95:", sum(not holds(x) for x in v), "of", len(v))
    g = np.load(f"{RUNS}final_{name}_grids.npz")
    d = g["rmse"][0] - g["rmse"][1]
    n = np.abs(g["me"][0, 0]) - np.abs(g["me"][1, 0])
    print("GEM-15 lower RMSE", int((d < 0).sum()), "of", d.size, "| reporting choices alone, by land", (d[0, :, :, 0, :] < 0).sum((0, 1)).tolist(), "of 6 each | GEM-15 nearer zero", int((n < 0).sum()), "of", n.size,
          "by land", (n < 0).sum((0, 1, 2)).tolist())
    for q, v in sorted(r["by region"].items(), key=lambda a: a[1]["gem11"]["mean_error"]):
        print("  region", q, {p: (round(v[p]["mean_error"], 2), round(v[p]["rmse"], 2)) for p in v})

for name in ("final_across", "final_across_second", "final_across_all"):
    a = load(name)["across"]
    print("\n=====", name)
    ways = list(next(iter(a.values())))
    for land in ("all", "open"):
        keys = [k for k in a if k.split()[1] == land]
        for w in ways:
            print(f"{land:5s}{w:36s}", {n: sum(holds(a[k][w][n]) for k in keys) for n in RANGES if all(n in a[k][w] for k in keys)}, "of", len(keys))
        print(land, "TOTAL", {n: sum(holds(a[k][w][n]) for k in keys for w in ways) for n in RANGES[:4]}, "of", len(keys) * len(ways))
    print("highest pixel coverage %.1f%%" % (100 * max(a[k][w]["pixel"]["coverage"] for k in a for w in ways)))
