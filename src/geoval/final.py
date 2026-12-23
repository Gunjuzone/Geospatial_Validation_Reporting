"""Final run.

Run: python -m geoval.final england|netherlands|france|france_second|france_all
Then: python -m geoval.final across [france|france_second|france_all]      (the French set to use; default france)
"""
import hashlib
import json
import subprocess
import sys
from datetime import date
from itertools import product

import numpy as np

from geoval.blocks import SEED, Blocks, across, cut, derive, few_regions, held_out
from geoval.errorcache import build_cache
from geoval.metrics import evaluate
from geoval.pilot import BREAKS, CELL, FOLDERS, PRODUCTS, ROOT, load_site
from geoval.sobol import sobol_full_grid
from geoval.spatial import PairSample

SIZES, MAIN_SIZES, SOBOL_SIZE = (300, 600, 1200, 2400, 4800), (300, 1200, 4800), 1200
LANDS = {"all": 0.5, "open": 0.25}
FACTORS = {"bias": ["none", "region", "block"], "weighting": ["pixel", "block"], "outlier": ["none", "fixed", "sd"],
           "terrain": ["as sampled", "flat", "steep"], "land": list(LANDS)}
PRACTICE = [[25, 1, 0], [16, 2], [15, 7, 5], [1, 0, 0], [1, 1]]
OUT = ROOT / "outputs/runs"


def load(country):
    """Stacked arrays for every site: (site, row, column)."""
    listed = [(f, s) for f in FOLDERS.get(country, (country,)) for s in json.loads((ROOT / "data/interim/pilot" / f / "sites.json").read_text())["sites"]]
    sites, got = [s for _, s in listed], []
    for f, s in listed:
        folder = ROOT / "data/interim/pilot" / f
        a = load_site(f, s)
        with np.load(folder / f"{s['x']}_{s['y']}_layers.npz") as z:
            a["built"] = z["built"] >= 0.5
        got.append(a)
    d = {k: np.array([a[k] for a in got]) for k in ("ok", "ref", "dtm", "slope", "built")}
    d["open"] = d["ok"] & (np.nan_to_num(d["ref"] - d["dtm"], nan=99.0) < 0.3)
    d["error"] = {p: np.array([a[p] - a["ref"] for a in got], "float32") for p in PRODUCTS}
    names, code = np.unique([s["region"] for s in sites], return_inverse=True)
    return d | {"x": [s["x"] for s in sites], "y": [s["y"] for s in sites], "region": code, "region_names": names.tolist()}


def stats_of(e):
    e = np.asarray(e, float)
    return {"mean_error": e.mean(), "rmse": np.sqrt((e**2).mean()), "nmad": 1.4826 * np.median(np.abs(e - np.median(e))), "mae": np.abs(e).mean(), "cells": e.size}


def in_kept_blocks(ok, k, min_share):
    """Valid cells that lie in blocks with enough valid cells, so tables and block tests use the same cells."""
    m, side = ok.shape[0], ok.shape[1]
    n = ok.reshape(m, side // k, k, side // k, k).sum((2, 4))
    return ok & np.repeat(np.repeat(n >= min_share * k * k, k, 1), k, 2)


def gaps(tables, draws=2000):
    """Baseline difference between products with intervals from resampling whole regions."""
    a, b = (tables[p] for p in PRODUCTS)
    members, rng, boot = [np.flatnonzero(a.region == r) for r in np.unique(a.region)], np.random.default_rng(SEED), []

    def both(i):
        n = a.n[i].sum()
        me, rm = [t.s1[i].sum() / n for t in (a, b)], [np.sqrt(t.s2[i].sum() / n) for t in (a, b)]
        return [rm[0] - rm[1], abs(me[0]) - abs(me[1]), *me]
    for _ in range(draws):
        boot.append(both(np.concatenate([members[q] for q in rng.integers(0, len(members), len(members))])))
    boot = np.array(boot)
    return {name: {"value": v, "ci95": np.percentile(boot[:, q], [2.5, 97.5]).tolist(), "se": boot[:, q].std(ddof=1)}
            for q, (name, v) in enumerate(zip(("rmse_gap", "abs_mean_error_gap", "mean_error_" + PRODUCTS[0], "mean_error_" + PRODUCTS[1]), both(np.arange(len(a.n)))))}


def spread(y, names, base):
    s = sobol_full_grid(y, names)
    return {"combinations": int(y.size), "baseline": float(base), "sd": y.std(), "range": [y.min(), y.max()],
            "sign_differs": float((np.sign(y) != np.sign(base)).mean()), "first": s["first"], "total": s["total"], "terms": s["terms"]}


def sobol_tests(d):
    """RMSE and mean error for every combination, and the shares of variance."""
    k, side = SOBOL_SIZE // CELL, d["ok"].shape[1]
    shape = [2] + [len(v) for v in FACTORS.values()]
    rmse, me, nmad, kept = (np.empty(shape) for _ in range(4))
    mixes, extra, clipped = None, {}, {}
    rows, cols = np.indices((side, side)) // k
    block = np.arange(len(d["ok"]))[:, None, None] * (side // k) ** 2 + rows * (side // k) + cols
    terrain = np.digitize(d["slope"], BREAKS)
    for li, (land, share) in enumerate(LANDS.items()):
        ok = d["ok"] if land == "all" else d["open"]
        count = np.bincount(block[ok], minlength=block.max() + 1)
        use = count >= share * k * k
        new = np.cumsum(use) - 1
        cells = ok & use[block]
        group = np.repeat(d["region"], (side // k) ** 2)[use]
        for pi, p in enumerate(PRODUCTS):
            c = build_cache(d["error"][p][cells], new[block[cells]], terrain[cells], group, 4, limit=150.0, width=0.1)
            clipped[f"{p} {land}"] = c.n_clipped
            if mixes is None:
                b, per = cut(d["error"][p], d["ok"], d["slope"], d["region"], k, share), c.counts.sum(2)
                lo, hi = np.quantile(b.slope, [1 / 3, 2 / 3])
                mixes = {"as sampled": None, "flat": per[b.slope <= lo].sum(0), "steep": per[b.slope >= hi].sum(0)}
            for pos in product(*(range(len(v)) for v in list(FACTORS.values())[:4])):
                bias, weight, outlier, mix = (v[q] for v, q in zip(FACTORS.values(), pos))
                r = evaluate(c, bias, weight, outlier, mixes[mix])
                at = (pi,) + pos + (li,)
                rmse[at], me[at], nmad[at], kept[at] = r["rmse"], r["me"], r["nmad"], r["kept"]
            for name, option in {"15 m": {"outlier": "fixed", "fixed_limit": 15.0}, "3 NMAD": {"outlier": "robust"}}.items():
                extra[f"{p} {land} {name}"] = {q: float(v) for q, v in evaluate(c, **option).items()}
            del c
    names, gap = list(FACTORS), rmse[0] - rmse[1]
    biased = me[:, 0]  # no bias removal
    nearer = np.abs(biased[0]) - np.abs(biased[1])
    result = {"rmse gap, 108": spread(gap, names, gap[0, 0, 0, 0, 0]), "rmse gap, no bias removal, 36": spread(gap[0], names[1:], gap[0, 0, 0, 0, 0]),
              "rmse gap, reporting only, 18": spread(gap[:, :, :, 0, 0], names[:3], gap[0, 0, 0, 0, 0]),
              "rmse gap, practice weights": sobol_full_grid(gap, names, PRACTICE),
              "abs mean error gap, 36": spread(nearer, names[1:], nearer[0, 0, 0, 0])}
    for pi, p in enumerate(PRODUCTS):
        result[f"rmse {p}, 108"] = spread(rmse[pi], names, rmse[(pi, 0, 0, 0, 0, 0)])
        result[f"mean error {p}, 36"] = spread(biased[pi], names[1:], biased[(pi, 0, 0, 0, 0)])
    result |= {"mixes": {m: None if v is None else (v / v.sum()).tolist() for m, v in mixes.items()}, "other outlier rules": extra,
               "lowest_share_kept": kept.min(), "outside_histogram": clipped}
    return result, {"rmse": rmse, "me": me, "nmad": nmad, "kept": kept}


def analyse(d, sizes=SIZES, main_sizes=MAIN_SIZES, n_draw=500, per_bin=20000):
    """Everything for one country. Returns the record, the Sobol grids and the block tables for the cross-country test."""
    record, tables = {"sites": len(d["ok"]), "regions": len(np.unique(d["region"])), "table": {}, "gaps": {}, "ranges": {}, "few_regions": {}, "spatial": {}}, {}
    k = SOBOL_SIZE // CELL
    masks = {"all": (d["ok"], 0.5), "open": (d["open"], 0.25), "built": (d["ok"] & d["built"], 50 / k**2)}
    for land, (ok, share) in masks.items():
        cells = in_kept_blocks(ok, k, share)
        record["table"][land] = {p: stats_of(d["error"][p][cells]) for p in PRODUCTS}
        record["table"][land]["share_of_valid_cells"] = ok.sum() / d["ok"].sum()
        record["gaps"][land] = gaps({p: cut(d["error"][p], ok, d["slope"], d["region"], k, share) for p in PRODUCTS})
    cells = in_kept_blocks(d["ok"], k, 0.5)
    record["by region"] = {d["region_names"][r]: {p: stats_of(d["error"][p][d["region"] == r][cells[d["region"] == r]]) for p in PRODUCTS}
                           for r in np.unique(d["region"])}
    record["sobol"], grids = sobol_tests(d)
    for land, share in LANDS.items():
        ok = d["ok"] if land == "all" else d["open"]
        for p in PRODUCTS:
            pairs = PairSample(d["error"][p], ok, d["x"], d["y"], d["region"], CELL, per_bin=per_bin, seed=SEED)
            for size in sizes:
                key, b = f"{p} {land} {size}", cut(d["error"][p], ok, d["slope"], d["region"], size // CELL, share)
                tables[key] = b
                record["ranges"][key] = held_out(b, size, pairs)
                record["ranges"][key]["from all regions"] = derive(b)
                record["ranges"][key]["counting blocks as evidence"] = 1.96 * b.mean.std(ddof=1) / np.sqrt(len(b.n))
                record["spatial"][key] = {n: 1.96 * pairs.sd(size, None, f)["sd"] for n, f in (("spatial", True), ("spatial, ordinary", False))}
                if size in main_sizes:
                    record["few_regions"][key] = few_regions(b, n_draw=n_draw)
            print("done", p, land, flush=True)
    return record, grids, tables


def log(record, folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    code = [ROOT / "src/geoval" / f for f in ("final.py", "blocks.py", "spatial.py", "transfer.py", "metrics.py", "errorcache.py", "sobol.py", "pilot.py", "datum.py")]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    record |= {"run": date.today().isoformat(), "seed": SEED, "commit": commit, "sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in code + files}}
    (folder / "result.json").write_text(json.dumps(record, indent=1, default=float))


def main(country):
    folder = OUT / f"final_{country}"
    record, grids, tables = analyse(load(country))
    np.savez(folder.parent / f"final_{country}_grids.npz", **grids)
    flat = {f"{key}|{f}": getattr(b, f) for key, b in tables.items() for f in ("n", "s1", "s2", "slope", "region")}
    np.savez(folder.parent / f"final_{country}_blocks.npz", **flat)
    log({"country": country} | record, folder, [ROOT / "data/interim/pilot" / f / "sites.json" for f in FOLDERS.get(country, (country,))])


def main_across(french="france"):
    """french: which set of French regions stands for France. Its label in the results stays france."""
    run = {"england": "england", "netherlands": "netherlands", "france": french}
    countries = tuple(run)
    data = {c: np.load(OUT / f"final_{run[c]}_blocks.npz") for c in countries}
    spatial = {c: json.loads((OUT / f"final_{run[c]}" / "result.json").read_text())["spatial"] for c in countries}
    record = {}
    for p, land, size in product(PRODUCTS, LANDS, MAIN_SIZES):
        key = f"{p} {land} {size}"
        tables = {c: Blocks(*(data[c][f"{key}|{f}"] for f in ("n", "s1", "s2", "slope", "region"))) for c in countries}
        record[key] = across(tables, {c: spatial[c][key] for c in countries})
    log({"french set": french, "across": record}, OUT / ("final_across" + french.removeprefix("france")), [OUT / f"final_{run[c]}_blocks.npz" for c in countries])


if __name__ == "__main__":
    main_across(*sys.argv[2:3]) if sys.argv[1] == "across" else main(sys.argv[1])
